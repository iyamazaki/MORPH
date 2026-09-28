import os
import sys
import numpy as np
import h5py
import random
import math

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

    def load_split(self, selected_idx, split, patch, num_data, num_geoms, num_queries, use_mu):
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
            if use_mu:
                data = np.zeros((num_data_k, 2, patch*(num_queries_k+num_geoms_k),2,5))
            else:
                data = np.zeros((num_data_k, 2, patch*(num_queries_k+num_geoms_k),5))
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
                        print(f"   {k}: Subgroup[{i}]: {name}", end="")
                        if use_mu:
                            # extract mu = (Fx,Fy,Fz, mass)
                            if True:
                                # Read attrs
                                #print(f"  : attr[OPParas] = {obj.attrs['OPParas']}")
                                mu = obj.attrs['OPParas']
                                # move mass to end -> (Fx,Fy,Fz, mass)
                                mu = np.concatenate((mu[1:], mu[0:1]))
                                print(f" (mu = {mu}) {obj}")
                            else:
                                # Tried to get it from name
                                name_parts = name.split("_")
                                mu = np.zeros(4)
                                if name_parts[0] == "hor":
                                    # load Fx
                                    mu[0] = name_parts[1]
                                elif name_parts[0] == "ver":
                                    # load Fy
                                    mu[1] = name_parts[1]
                                elif name_parts[0] == "dia":
                                    # load Fz
                                    mu[2] = name_parts[1]
                                else:
                                    print(f"\n Invalid group name {name}\n")
                                sys.exit(0)
                                # mass
                                mu[3] = name_parts[2]
                                print(f" ({name_parts}->{mu}) {obj}")
                        else:
                            print(f" {obj}")
                        if k == 0:
                            for name_i, obj_i in obj.items():
                                if isinstance(obj_i, h5py.Dataset):
                                    print(f"      > object: {name_i} with shape {obj_i.shape}")
                                elif isinstance(obj_i, h5py.Group):
                                    print(f"      > group: {name_i} {obj_i}")
                        # insert data
                        num_queries_p=patch*num_queries_k
                        if use_mu:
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
                        else:
                            # insert query points
                            data[k][0][0:num_queries_p,:4] = np.repeat(obj['xyzd' ][query_ids][:], patch, axis=0) # input (x,y,z)-cordinate + sdf
                            data[k][1][0:num_queries_p,:4] = np.repeat(obj['field'][query_ids][:], patch, axis=0) # output (dx,dy,dz)-displacement + stress
                            data[k][0][0:num_queries_p, 4] = 1 # mark as query point
                            data[k][1][0:num_queries_p, 4] = 1 # mark as query point
                            # insert geometry points
                            data[k][0][num_queries_p:,:3] = np.repeat(geom[geom_ids][:], patch, axis=0)       # (x,y,z)-cordinate
                            data[k][0][num_queries_p:, 3] = np.repeat(obj['sdf'][geom_ids][:], patch, axis=0) # + sdf
                            data[k][0][num_queries_p:, 4] = 0 # mark as geomery point
                            data[k][1][num_queries_p:, 4] = 0 # mark as geometry point (NOTE: target is all-zeros for geomerty point)
                        if k == 0:
                            #print(f"{geom_ids}")
                            #print(f"{geom[geom_ids][:]}")
                            #print(f"> input  dataset with {num_queries_k} query points and {num_geoms_k} geometry points:\n{data[i][0]}")
                            #print(f"> output dataset with {num_queries_k} query points and {num_geoms_k} geometry points:\n{data[i][1]}")
                            print(f"       XYZD    : {obj['xyzd'][query_ids[0:1],:]}")
                            if use_mu:
                                print(f"       > Input : {data[k][0][0,0,:]}")
                                print(f"               : {data[k][0][0,1,:]}")
                                with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                                    print(f"\n  ** >\n{data[k][0][0:10,:,:]}\n")
                            else:
                                print(f"       > Input : {data[k][0][0:1,:]}")
                                print(f"               : {data[k][0][-1,:]}")
                            print(f"       Field   : {obj['field'][query_ids[0:1],:]}")
                            if use_mu:
                                print(f"       > Output: {data[k][1][0,0,:]}")
                                print(f"               : {data[k][1][0,1,:]}")
                                with np.printoptions(formatter={'float': '{:0.2e}'.format}):
                                    print(f"\n  ** >\n{data[k][1][0:10,:,:]}\n")
                            else:
                                print(f"       > Output: {data[k][1][0:1,:]}")
                                print(f"               : {data[k][1][-1,:]}")
                        k=k+1
                        if k == num_data_k:
                            break;
                i=i+1
        return data

    def split_train(self, selected_idx, patch, num_data, num_geoms, num_queries, use_mu, val_ratio):
        # output in [N, T, D, H, W, C, F]
        print(f"[{self.dataset_name}] Importing training data...")
        train = self.load_split(selected_idx, 'train',patch, num_data, num_geoms, num_queries, use_mu)
        print(f"{train.shape}", end="")
        if use_mu:
            # (N,T, D, C,F) -> (N,T, D,H,W, C,F)
            # Note: five fields with two components [x,y,z, sdf, flag] and [Fx,Fy,Fz, mass, flag] (max_components = 3)
            print(f" > calling inflate_array with test array [B,T, D, C,F] of shape {train.shape} with axes=[3,4]")
            train = self.inflate_array(train, axes=[3,4])
        else:
            # Note: five fields [x,y,z, sdf, flag] with one component (max_component = 3)
            # (N,T, D, F) -> (N,T, D,H,W, C,F)
            print(f" > calling inflate_array with test array [B,T, D, F] of shape {train.shape} with axes=[3,4, 5]")
            train = self.inflate_array(train, axes=[3,4, 5])
        print(f" -> {train.shape} for (N,T, D,H,W, C,F)")
        print(f"\n[{self.dataset_name}] Importing validation data...")
        #val, num_geoms_k, num_queries_k = self.load_split(selected_idx, 'val', math.ceil(num_geoms_k/10), math.ceil(num_queries_k/10))
        num_val = min(math.ceil(val_ratio*num_data), 256)
        val = self.load_split(selected_idx, 'val',patch, num_val, num_geoms, num_queries, use_mu)
        if use_mu:
            val = self.inflate_array(val, axes=[3,4])
        else:
            val = self.inflate_array(val, axes=[3,4, 5])
        print(f" -> {val.shape} for (N,T, D,H,W, C,F)")

        return train, val

    def split_test(self, selected_idx, patch, num_data, num_geoms, num_queries, use_mu):
        # ouput in [B,T, D,H,W,  C,F]
        print(f"\nIn split_test(idx = {selected_idx})")
        print(f"[{self.dataset_name}] Importing test data...")
        print(f" > calling load_split()")
        test = self.load_split(selected_idx, 'test',patch, num_data, num_geoms, num_queries, use_mu)

        if use_mu:
            print(f" > calling inflate_array with test array [B,T, D, C,F] of shape {test.shape} with axes=[3,4]")
            print(f" >  where output format is [0:batches, 1:time-steps, 2,3,4:(depth,height,width), 5:fields, 6:components")
            test = self.inflate_array(test, axes=[3,4]) # one fiels with four component
        else:
            print(f" > calling inflate_array with test array [B,T, D, C] of shape {test.shape} with axes=[3,4, 5]")
            print(f" >  where output format is [0:batches, 1:time-steps, 2,3,4:(depth,height,width), 5:fields, 6:components")
            test = self.inflate_array(test, axes=[3,4, 5]) # one field with four component
        print(f" -> {test.shape} for (N,T, D,H,W, C,F)")
        return test
