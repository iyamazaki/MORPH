import os
import sys
import numpy as np
import h5py
import random
import math

import time
from scipy.spatial import cKDTree


class GFMDataLoader:
    def __init__(self, data_path, dataset_name='GFM'):
        self.data_path = data_path
        self.dataset_name = dataset_name
        random.seed(0)

    def inflate_array(self, arr, axes):
        print(f" > inflate_array of shape = {arr.shape} along axes = {axes}")
        for ax in sorted(axes):
            print(f" >  np.expand(arr of shape {arr.shape} along {ax} axis")
            arr = np.expand_dims(arr, axis=ax)
        return arr

    # TSP ordering
    def morton_order_nd(self, points):
        p_min = points.min(axis=0)
        p_max = points.max(axis=0)
        span = np.where(p_max - p_min == 0, 1.0, p_max - p_min)
        norm = ((points - p_min) / span * 65535).astype(np.uint32)
        n, d = norm.shape
        morton_codes = np.zeros(n, dtype=np.uint64)
        bits_per_dim = min(16, 64 // d)
        norm = norm >> (16 - bits_per_dim)
        for bit in range(bits_per_dim):
            for dim in range(d):
                morton_codes |= ((norm[:, dim].astype(np.uint64) >> bit) & 1) << (bit * d + dim)
        return np.argsort(morton_codes)


    def tsp_order(self, points, n_neighbors, verbose):
        tic = time.perf_counter()
        n_points = len(points)
        tree = cKDTree(points)

        # Precompute k nearest neighbors for all points
        knn = cKDTree(points)
        _, knn_indices = tree.query(points, k=n_neighbors, workers=-1)
        toc = time.perf_counter()
        if verbose:
            print(f"     > kNN tree {toc-tic:.2e} seconds",end="")

        # Spatial fallback order (Morton curve) so unvisited jumps stay nearby in O(1)
        tic = time.perf_counter()
        spatial_fallback = self.morton_order_nd(points)
        fb_ptr = 0
        toc = time.perf_counter()
        if verbose:
            print(f", Morton order {toc-tic:.2e} seconds",end="")

        # Keep track of unvisited indices for fast fallback when local kNN is exhausted
        tic = time.perf_counter()
        visited = np.zeros(n_points, dtype=bool)
        order = np.empty(n_points, dtype=np.int64)

        start_idx = 0
        curr = start_idx
        order[0] = curr
        visited[curr] = True

        n_not_found = 0
        for step in range(1, n_points):
            # 1. Check precomputed k-nearest neighbors first
            found = False
            for neighbor in knn_indices[curr]:
                if not visited[neighbor]:
                    curr = neighbor
                    found = True
                    break
            if not found:
                n_not_found = n_not_found + 1
                if True:
                    # 2. Instant O(1) spatial jump when all 5 neighbors are visited
                    while visited[spatial_fallback[fb_ptr]]:
                        fb_ptr += 1
                    curr = spatial_fallback[fb_ptr]
                else:
                    # 2. If all k local neighbors are visited, query the tree for the closest unvisited point
                    # Query progressively larger neighborhoods or query remaining unvisited points
                    remaining = np.flatnonzero(~visited)
                    if len(remaining) == 1:
                        curr = remaining[0]
                    else:
                        sub_tree = cKDTree(points[remaining])
                        _, idx = sub_tree.query(points[curr], k=1)
                        curr = remaining[idx]
            order[step] = curr
            visited[curr] = True
        toc = time.perf_counter()
        if verbose:
            print(f", TSP({n_neighbors}) ordering {toc-tic:.2e} seconds ({n_not_found} not found / {n_points} total points)")
        return order

    # TSP + SDF
    def tsp_hilbert_order(self, points, k=15, sdf_weight=1.5, start_idx=0):
        """
        Computes TSP ordering using 4D weighted distance: [x, y, z, sdf_weight * sdf].
        Returns the untouched original (N, 4) rows in the new order.
        """
        # Build 4D feature space for distance calculation only
        search_space = points.copy()
        search_space[:, 3] *= sdf_weight  # Weight SDF relative to (x, y, z)
        n = len(search_space)

        # 1. kNN search now respects both 3D proximity AND similar SDF values
        tree = cKDTree(search_space)
        _, knn_indices = tree.query(search_space, k=min(k + 1, n), workers=-1)
        knn_indices = knn_indices[:, 1:]

        # 2. 3D Hilbert fallback (still uses spatial x, y, z)
        hilbert_fallback, _ = self.hilbert_order(points)
        fb_ptr = 0

        visited = np.zeros(n, dtype=bool)
        order = np.empty(n, dtype=np.int64)

        curr = start_idx
        order[0] = curr
        visited[curr] = True

        for step in range(1, n):
            found = False
            for neighbor in knn_indices[curr]:
                if not visited[neighbor]:
                    curr = neighbor
                    found = True
                    break

            if not found:
                while visited[hilbert_fallback[fb_ptr]]:
                    fb_ptr += 1
                curr = hilbert_fallback[fb_ptr]

            order[step] = curr
            visited[curr] = True

        # Return original unscaled data in the new TSP order
        return order, points[order]


    # Hilbert ordering
    def hilbert_order(self, points, order_bits=16, normalize=False):
        """
        Reorders an (N, 4) array of [x, y, z, sdf] along a 3D Hilbert space-filling curve.

        Parameters:
        - points: (N, 4) array with columns [x, y, z, sdf]
        - order_bits: Hilbert grid resolution per axis (default 16 -> 65,536^3)
        - normalize: if True, scales (x, y, z) to [-1, 1] and sdf by the same spatial scale

        Returns:
        - order_idx: (N,) permutation indices (use inv_idx = np.argsort(order_idx) to un-sort)
        - ordered_points: (N, 4) reordered array [x, y, z, sdf]
        """
        points = np.asarray(points)
        coords = points[:, :3].astype(np.float64)
        n = len(coords)

        # 1. Map (x, y, z) to integer grid [0, 2^order_bits - 1]
        p_min = coords.min(axis=0)
        p_max = coords.max(axis=0)
        span = np.where(p_max - p_min == 0, 1.0, p_max - p_min)
        max_val = (1 << order_bits) - 1
        X = np.clip(((coords - p_min) / span * max_val), 0, max_val).astype(np.uint64)

        # 2. Skilling's algorithm: 3D grid coordinates -> 3D Hilbert index
        M = np.uint64(1 << (order_bits - 1))
        Q = M
        while Q > 1:
            P = Q - 1
            for i in range(3):
                cond = (X[:, i] & Q) != 0
                X[:, 0] = np.where(cond, X[:, 0] ^ P, X[:, 0])
                if i > 0:
                    t = (X[:, 0] ^ X[:, i]) & P
                    X[:, 0] ^= t
                    X[:, i] ^= t
            Q >>= 1

        for i in range(1, 3):
            X[:, i] ^= X[:, i - 1]
        t = np.uint64(0)
        Q = M
        while Q > 1:
            cond = (X[:, 2] & Q) != 0
            t ^= np.where(cond, Q - 1, np.uint64(0))
            Q >>= 1
        for i in range(3):
            X[:, i] ^= t

        hilbert_idx = np.zeros(n, dtype=np.uint64)
        for b in range(order_bits):
            hilbert_idx |= ((X[:, 0] >> b) & 1) << (3 * b + 2)
            hilbert_idx |= ((X[:, 1] >> b) & 1) << (3 * b + 1)
            hilbert_idx |= ((X[:, 2] >> b) & 1) << (3 * b)

        # 3. Reorder the (N, 4) array
        order_idx = np.argsort(hilbert_idx)
        ordered_points = points[order_idx].astype(np.float32, copy=True)

        # 4. Optional isotropic normalization (keeps x, y, z, and sdf in identical units)
        if normalize:
            c_min = ordered_points[:, :3].min(axis=0, keepdims=True)
            c_max = ordered_points[:, :3].max(axis=0, keepdims=True)
            max_span = float(np.max(c_max - c_min))
            if max_span > 0:
                center = 0.5 * (c_min + c_max)
                ordered_points[:, :3] = 2.0 * (ordered_points[:, :3] - center) / max_span
                ordered_points[:, 3] = 2.0 * ordered_points[:, 3] / max_span

        return order_idx, ordered_points


    def load_split(self, selected_idx, split, patch, num_data, num_geoms, num_queries):
        split_path = os.path.join(self.data_path, split)
        print(f" > In load_split(split_path = {split_path}")
        files = [f for f in os.listdir(split_path)
                 if f.endswith('.h5') or f.endswith('.hdf5')]

        if not files:
            raise FileNotFoundError(f"No HDF5 files found in {split_path}")
        for file_i in files:
            print(f" > file: {file_i}")

        fname = files[selected_idx]
        print(f'Selecting only 1 file: {fname}')

        fullpath = os.path.join(split_path, fname)
        print(f'Reading from: {fullpath}')
        with h5py.File(fullpath, 'r') as f5:
            # loading data (N,T, D,H,W, C,F)
            # N=num_groups, T=2, F=1, C=4, D=num_points, H=1, W=1,
            #  each data = ['xyzd' 'field'] for T=0,1 (one vector field with [x;y;z; sdf] = F=1, C=4)
            print(f" > data {f5} ({fullpath}) with keys {list(f5.keys())}:")
            print(f" > f5['cases'] = {f5['cases']}")
            group = f5['cases']
            group_keys = group.keys();
            # sampling data sets
            num_groups = len(group_keys) - 1
            num_groups_digit = len(str(num_groups))
            if num_data >= 0 and num_data < num_groups:
                num_data_k = min(num_data, num_groups)
                data_ids = random.sample(range(0, num_groups), num_data_k) # random-sampling data sets
                data_ids.sort() # sort
            else:
                num_data_k = num_groups
                data_ids = range(num_data_k)
            # sampling query points
            num_queries_tot = group[list(group_keys)[0]]['field'].shape[0]
            if num_queries >= 0 and num_queries < num_queries_tot:
                num_queries_k = min(num_queries, num_queries_tot)
                query_ids = random.sample(range(0, num_queries_tot), num_queries_k) # random-sampling query points
                query_ids.sort() # sort
            else:
                num_queries_k = num_queries_tot
                query_ids = range(num_queries_k)
            # sampling geometry points
            num_geoms_tot = group[list(group_keys)[0]]['sdf'].shape[0]
            print(f" num_geoms = {num_geoms} / {num_geoms_tot}")
            if num_geoms >= 0 and num_geoms < num_geoms_tot:
                num_geoms_k = min(num_geoms, num_geoms_tot)
                geom_ids = random.sample(range(0, num_geoms_tot), num_geoms_k) # random-sampling geomerty points
                geom_ids.sort() # sort
            else:
                num_geoms_k = num_geoms_tot
                geom_ids = range(num_geoms_k)
            # extract geometry data
            geom = group['points_geo']
            data = np.zeros((num_data_k, 2, patch*(num_queries_k+num_geoms_k),2,5))
            print(f" > num_groups = {num_groups} => {num_data_k}"
                  f" x (patch={patch})*(num_queries = {num_queries_tot} => {num_queries_k}"
                  f" + num_geoms = {num_geoms_tot} => {num_geoms_k}): size(data) = {data.shape}")
            i = 0
            k = 0
            for name, obj in group.items():
                if isinstance(obj, h5py.Dataset):
                    print(f"   Dataset[{i}]: {name} with shape {obj.shape}, {obj[0]}")
                elif isinstance(obj, h5py.Group):
                    if i == data_ids[k]:
                        print(f"   {k}\t: Subgroup[{str(i):<{num_groups_digit}}]: {name}\t", end="")
                        # extract mu = (Fx,Fy,Fz, mass)
                        #print(f"  : attr[OPParas] = {obj.attrs['OPParas']}")
                        mu = obj.attrs['OPParas']
                        # move mass to end -> (Fx,Fy,Fz, mass)
                        mu = np.concatenate((mu[1:], mu[0:1]))
                        print(f" (mu = {mu}) {obj}")
                        if k == 0:
                            for name_i, obj_i in obj.items():
                                if isinstance(obj_i, h5py.Dataset):
                                    print(f"      > object: {name_i} with shape {obj_i.shape}")
                                elif isinstance(obj_i, h5py.Group):
                                    print(f"      > group: {name_i} {obj_i}")
                        order_points = True
                        if order_points: # reorder
                            # input point sets (append query with geometry points)
                            input_set = np.zeros((num_queries_k+num_geoms_k,5));
                            # > query points
                            input_set[:num_queries_k, :4] = obj['xyzd'][query_ids,:] # (x,y,z)-cordinate + sdf
                            input_set[:num_queries_k,  4] = 1
                            # > geometry points
                            input_set[num_queries_k:, :3] = geom[geom_ids][:]        # (x,y,z)-cordinate
                            input_set[num_queries_k:,  3] = obj['sdf'][geom_ids][:]  # sdf
                            input_set[num_queries_k:,  4] = 0
                            # input mu
                            global_mu = np.zeros((num_queries_k+num_geoms_k,5));
                            global_mu[:,:4] = mu
                            global_mu[:num_queries_k, 4] = 1
                            # output point sets
                            output_set = np.zeros((num_queries_k+num_geoms_k,5));
                            output_set[:num_queries_k, :4] = obj['field'][query_ids,:] # (x,y,z)-displacement + stress
                            output_set[:num_queries_k,  4] = 1
                            # compute ordering
                            order_option = 1
                            n_neighbors = 5
                            if order_option == 0:
                                # none
                                num_inputs = input_set.shape[0]
                                order = np.arange(num_inputs, dtype=np.int64)
                            elif order_option == 1:
                                # Travel-sales-person
                                points = input_set[:,:3];
                                order = self.tsp_order(points=points, n_neighbors=n_neighbors, verbose=True)
                            else:
                                # Hilbert
                                points = input_set[:,:4];
                                #order, _ = self.hilbert_order(points=points, normalize=False)
                                order, _ = self.tsp_hilbert_order(points=points, k=n_neighbors)
                            # apply ordering
                            #print(f"TSP order: {points.shape} {input_set} -> {order.shape} {order} -> {input_set[order,:]}")
                            global_mu   = global_mu[order,:]
                            input_set  = input_set[order,:]
                            output_set = output_set[order,:]

                        # insert data
                        num_queries_p=patch*num_queries_k
                        if order_points:
                            # Input
                            data[k][0][:,0,:] = np.repeat(input_set, patch, axis=0)
                            data[k][0][:,1,:] = np.repeat(global_mu, patch, axis=0)
                            # Output
                            data[k][1][:,0,:] = np.repeat(output_set, patch, axis=0) 
                            data[k][1][:,1,:] = np.repeat(global_mu,  patch, axis=0)
                        else:
                            # insert query points
                            # Input
                            data[k][0][0:num_queries_p,0,:4] = np.repeat(obj['xyzd'][query_ids][:], patch, axis=0)  # input ( x, y, z)-cordinate + sdf
                            data[k][0][0:num_queries_p,1,:4] = mu  # input (Fx,Fy,Fz)-load + mass
                            #data[k][0][0:num_queries_p,1,:4] = data[k][0][0:num_queries_p,0,:4] # debuggin multiple comp
                            data[k][0][0:num_queries_p,0, 4] = 1   # mark as query point
                            data[k][0][0:num_queries_p,1, 4] = 1   # mark as query point
                            # Output
                            data[k][1][0:num_queries_p,0,:4] = np.repeat(obj['field'][query_ids][:], patch, axis=0) # output (dx,dy,dz)-displacement + stress
                            data[k][1][0:num_queries_p,0, 4] = 1 # mark as query point
                            # insert geometry points
                            data[k][0][num_queries_p:,0,:3] = np.repeat(geom[geom_ids][:], patch, axis=0)       # (x,y,z)-cordinate
                            data[k][0][num_queries_p:,0, 3] = np.repeat(obj['sdf'][geom_ids][:], patch, axis=0) # + sdf
                            data[k][0][num_queries_p:,1,:4] = mu # (Fx,Fy,Fz, mass)
                            #data[k][0][num_queries_p:,1,:4] = data[k][0][num_queries_p:,0, :4] # debugging multiple comp
                            data[k][0][num_queries_p:,0, 4] = 0 # mark as geomery point
                            data[k][1][num_queries_p:,0, 4] = 0 # mark as geometry point (NOTE: target is all-zeros for geomerty point)
                        if k == 0:
                            #print(f"{geom_ids}")
                            #print(f"{geom[geom_ids][:]}")
                            #print(f"> input  dataset with {num_queries_k} query points and {num_geoms_k} geometry points:\n{data[i][0]}")
                            #print(f"> output dataset with {num_queries_k} query points and {num_geoms_k} geometry points:\n{data[i][1]}")
                            with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                                print(f"       XYZD    : {obj['xyzd'][query_ids[0:1],:]}")
                                print(f"       > Input : {data[k][0][0,0,:]}")
                                print(f"               : {data[k][0][0,1,:]}")
                                print(f"\n  ** >\n{data[k][0][0:10,:,:]}\n")
                                print(f"       Field   : {obj['field'][query_ids[0:1],:]}")
                                print(f"       > Output: {data[k][1][0,0,:]}")
                                print(f"               : {data[k][1][0,1,:]}")
                                print(f"\n  ** >\n{data[k][1][0:10,:,:]}\n")

                        k=k+1
                        if k == num_data_k:
                            break;
                i=i+1
        return data

    def split_train(self, selected_idx, patch, num_data, num_geoms, num_queries, val_ratio):
        # output in [N, T, D, H, W, C, F]
        print(f"[{self.dataset_name}] Importing training data...")
        train = self.load_split(selected_idx, 'train',patch, num_data, num_geoms, num_queries)
        print(f"{train.shape}", end="")
        # (N,T, D, C,F) -> (N,T, D,H,W, C,F)
        # Note: five fields with two components [x,y,z, sdf, flag] and [Fx,Fy,Fz, mass, flag] (max_components = 3)
        print(f" > calling inflate_array with test array [B,T, D, C,F] of shape {train.shape} with axes=[3,4]")
        train = self.inflate_array(train, axes=[3,4])
        print(f" -> {train.shape} for (N,T, D,H,W, C,F)")
        print(f"\n[{self.dataset_name}] Importing validation data...")
        #val, num_geoms_k, num_queries_k = self.load_split(selected_idx, 'val', math.ceil(num_geoms_k/10), math.ceil(num_queries_k/10))
        num_val = min(math.ceil(val_ratio*num_data), 256)
        val = self.load_split(selected_idx, 'val',patch, num_val, num_geoms, num_queries)
        val = self.inflate_array(val, axes=[3,4])
        print(f" -> {val.shape} for (N,T, D,H,W, C,F)")

        return train, val

    def split_test(self, selected_idx, patch, num_data, num_geoms, num_queries):
        # ouput in [B,T, D,H,W,  C,F]
        print(f"\nIn split_test(idx = {selected_idx})")
        print(f"[{self.dataset_name}] Importing test data...")
        print(f" > calling load_split()")
        test = self.load_split(selected_idx, 'test',patch, num_data, num_geoms, num_queries)

        print(f" > calling inflate_array with test array [B,T, D, C,F] of shape {test.shape} with axes=[3,4]")
        print(f" >  where output format is [0:batches, 1:time-steps, 2,3,4:(depth,height,width), 5:fields, 6:components")
        test = self.inflate_array(test, axes=[3,4]) # one fiels with four component
        print(f" -> {test.shape} for (N,T, D,H,W, C,F)")
        return test
