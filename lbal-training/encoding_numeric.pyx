"""Typed numeric writes; retain Python math functions and bounds checking."""
import math
import numpy as np
cimport numpy as cnp


cdef class EncodingArrays:
    cdef Py_ssize_t n,k,capacity,fields
    cdef float[:,::1] values
    cdef cnp.npy_bool[:,::1] masks
    cdef list ids,kinds,attrs

    def __init__(self,Py_ssize_t fields,Py_ssize_t capacity=256):
        self.n=0;self.k=1;self.capacity=capacity;self.fields=fields
        self.values=np.empty((capacity,fields),np.float32)
        self.masks=np.empty((capacity,fields),np.bool_)
        self.ids=[];self.kinds=[];self.attrs=[]

    def write_numbers(self,base,dict numbers,dict columns,set raw):
        cdef Py_ssize_t col
        cdef double numeric
        cdef float[::1] base_values
        cdef cnp.npy_bool[::1] base_mask
        if self.n==self.capacity:
            self.capacity*=2
            values=np.empty((self.capacity,self.fields),np.float32)
            masks=np.empty((self.capacity,self.fields),np.bool_)
            values[:self.n]=self.values[:self.n];masks[:self.n]=self.masks[:self.n]
            self.values=values;self.masks=masks
        if base is None:
            for col in range(self.fields):self.values[self.n,col]=0.;self.masks[self.n,col]=False
        else:
            base_values=base[0];base_mask=base[1]
            for col in range(self.fields):self.values[self.n,col]=base_values[col];self.masks[self.n,col]=base_mask[col]
        for name,value in numbers.items():
            if value is None:
                if base is not None and name in columns:
                    col=columns[name];self.values[self.n,col]=0.;self.masks[self.n,col]=False
                continue
            numeric=float(value)
            if not math.isfinite(numeric):raise ValueError(f'Non-finite {name}')
            col=columns[name]
            self.values[self.n,col]=numeric if name in raw else math.copysign(math.log1p(abs(numeric)),numeric)
            self.masks[self.n,col]=True

    def emit(self,kind,identity,attrs):
        self.ids.append(identity);self.kinds.append(kind);self.attrs.append(attrs)
        self.k=max(self.k,len(attrs));self.n+=1
        return self.n-1

    def finish(self,actions):
        cdef cnp.int64_t[:,::1] attr_values=np.zeros((self.n,self.k),np.int64)
        cdef cnp.npy_bool[:,::1] attr_mask=np.zeros((self.n,self.k),np.bool_)
        cdef Py_ssize_t i,j
        for i in range(self.n):
            a=self.attrs[i]
            for j in range(len(a)):attr_values[i,j]=a[j];attr_mask[i,j]=True
        result=dict(token_ids=np.asarray(self.ids,np.int64),token_kinds=np.asarray(self.kinds,np.int64),
                    token_values=np.asarray(self.values[:self.n]).copy(),value_mask=np.asarray(self.masks[:self.n]).copy(),
                    token_attributes=np.asarray(attr_values),attribute_mask=np.asarray(attr_mask))
        for key,dtype in [('kind',np.int64),('target',np.int64),('distribution',np.int64),('values',np.float32)]:
            out={'kind':'action_kinds','target':'action_targets','distribution':'action_distributions','values':'action_values'}[key]
            result[out]=np.asarray([a[key] for a in actions],dtype=dtype)
        result['action_values']=result['action_values'].reshape(len(actions),2)
        return result


def fill_numbers(cnp.ndarray[cnp.float32_t,ndim=1] values,
                 cnp.ndarray[cnp.npy_bool,ndim=1] mask,
                 dict numbers,dict columns,set raw,bint has_base):
    cdef Py_ssize_t col
    cdef double numeric
    for name,value in numbers.items():
        if value is None:
            if has_base and name in columns:
                col=columns[name];values[col]=0.0;mask[col]=False
            continue
        numeric=float(value)
        if not math.isfinite(numeric):raise ValueError(f'Non-finite {name}')
        col=columns[name]
        values[col]=numeric if name in raw else math.copysign(math.log1p(abs(numeric)),numeric)
        mask[col]=True
