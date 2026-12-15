"""Continuous tensor Lagrange elements with a single physical center DOF.

Positive independent Gauss quadrature is used for assembly. All integrals
omit the same 2*pi azimuthal factor. Local and global tensors are radial-fast.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from numpy.polynomial import Polynomial
from numpy.polynomial.legendre import leggauss


class LineSpace:
    def __init__(self, edges, p=2, quadrature=None):
        self.edges=np.asarray(edges,dtype=float)
        self.p=int(p);self.ne=len(self.edges)-1
        if p not in (1,2,3) or np.any(np.diff(self.edges)<=0):
            raise ValueError('Q1/Q2/Q3 and increasing element edges required.')
        reference_nodes={1:np.array([-1.,1.]),2:np.array([-1.,0.,1.]),
                         3:np.array([-1.,-1/np.sqrt(5),1/np.sqrt(5),1.])}[p]
        self.reference_nodes=reference_nodes
        self.nq=int(quadrature or (2*p+2))
        self.q_ref,self.w_ref=leggauss(self.nq)
        self.polynomials=[]
        for i,node in enumerate(reference_nodes):
            roots=np.delete(reference_nodes,i)
            poly=Polynomial.fromroots(roots)
            self.polynomials.append(poly/poly(node))
        self.value=np.array([poly(self.q_ref) for poly in self.polynomials]).T
        self.derivative=np.array([poly.deriv()(self.q_ref) for poly in self.polynomials]).T
        self.connectivity=np.arange(self.ne)[:,None]*p+np.arange(p+1)[None,:]
        self.ndof=self.ne*p+1
        self.lengths=np.diff(self.edges)
        points=(self.edges[:-1,None]+.5*self.lengths[:,None]*(self.q_ref+1))
        weights=.5*self.lengths[:,None]*self.w_ref
        self.points=points.ravel()
        self.weights=weights.ravel()
        self.nodes=np.empty(self.ndof)
        for e in range(self.ne):
            self.nodes[self.connectivity[e]]=self.edges[e]+.5*self.lengths[e]*(reference_nodes+1)
        row=np.arange(self.ne*self.nq).reshape(self.ne,self.nq)
        rows=np.broadcast_to(row[:,:,None],(self.ne,self.nq,p+1)).ravel()
        cols=np.broadcast_to(self.connectivity[:,None,:],(self.ne,self.nq,p+1)).ravel()
        values=np.broadcast_to(self.value,(self.ne,self.nq,p+1)).ravel()
        derivatives=(self.derivative[None,:,:]*2/self.lengths[:,None,None]).ravel()
        self.B=sparse.csr_matrix((values,(rows,cols)),shape=(self.ne*self.nq,self.ndof))
        self.D=sparse.csr_matrix((derivatives,(rows,cols)),shape=(self.ne*self.nq,self.ndof))

    def evaluation(self,points,derivative=False):
        x=np.atleast_1d(points).astype(float)
        if np.any(x<self.edges[0]-1e-12) or np.any(x>self.edges[-1]+1e-12):
            raise ValueError('Evaluation outside line mesh.')
        element=np.searchsorted(self.edges,x,side='right')-1
        element=np.clip(element,0,self.ne-1)
        local=2*(x-self.edges[element])/self.lengths[element]-1
        value=np.array([(poly.deriv()(local)*2/self.lengths[element] if derivative else poly(local))
                        for poly in self.polynomials]).T
        rows=np.repeat(np.arange(len(x)),self.p+1)
        cols=self.connectivity[element].ravel()
        return sparse.csr_matrix((value.ravel(),(rows,cols)),shape=(len(x),self.ndof))


class TensorSphere:
    def __init__(self,nr_elements=16,nmu_elements=24,p=2,radius=1e-3,
                 quadrature=None,radial_grading=1.):
        self.p=int(p);self.nr_elements=int(nr_elements);self.nmu_elements=int(nmu_elements)
        self.radius=float(radius)
        self.quadrature=int(quadrature or (2*p+2))
        if min(self.nr_elements,self.nmu_elements)<1 or radius<=0:
            raise ValueError('Positive radius and element counts required.')
        self.r_edges=self.radius*np.linspace(0,1,self.nr_elements+1)**radial_grading
        self.mu_edges=np.linspace(-1,1,self.nmu_elements+1)
        self.r_space=LineSpace(self.r_edges,p,self.quadrature)
        self.mu_space=LineSpace(self.mu_edges,p,self.quadrature)
        self.nr_nodes=self.r_space.ndof;self.nmu_nodes=self.mu_space.ndof
        self.r=self.r_space.nodes;self.mu=self.mu_space.nodes
        self.shape=(self.nr_nodes,self.nmu_nodes)
        self.ndof=1+(self.nr_nodes-1)*self.nmu_nodes
        self.size=self.ndof
        index=np.empty(self.shape,dtype=np.int64)
        index[0,:]=0
        index[1:,:]=1+np.arange(self.ndof-1).reshape((self.nr_nodes-1,self.nmu_nodes),order='F')
        self.index=index
        # Element e=er+Nr_elements*emu, local a=ar+(p+1)*amu.
        er=np.tile(np.arange(self.nr_elements),self.nmu_elements)
        em=np.repeat(np.arange(self.nmu_elements),self.nr_elements)
        ar=np.tile(np.arange(p+1),p+1);am=np.repeat(np.arange(p+1),p+1)
        self.element_r=er;self.element_mu=em
        self.element_dofs=index[er[:,None]*p+ar,em[:,None]*p+am]
        qr=np.tile(np.arange(self.quadrature),self.quadrature)
        qm=np.repeat(np.arange(self.quadrature),self.quadrature)
        self.B=(self.r_space.value[qr,:,None]*self.mu_space.value[qm,None,:]).reshape(
            (self.quadrature**2,(p+1)**2),order='F')
        self.Dr=(self.r_space.derivative[qr,:,None]*self.mu_space.value[qm,None,:]).reshape(
            (self.quadrature**2,(p+1)**2),order='F')
        self.Dmu=(self.r_space.value[qr,:,None]*self.mu_space.derivative[qm,None,:]).reshape(
            (self.quadrature**2,(p+1)**2),order='F')
        self.inv_jac_r=2/self.r_space.lengths[er]
        self.inv_jac_mu=2/self.mu_space.lengths[em]
        self.rq=self.r_space.points.reshape(self.nr_elements,self.quadrature)[er[:,None],qr]
        self.muq=self.mu_space.points.reshape(self.nmu_elements,self.quadrature)[em[:,None],qm]
        self.weights=(self.r_space.weights.reshape(self.nr_elements,self.quadrature)[er[:,None],qr]*
                      self.mu_space.weights.reshape(self.nmu_elements,self.quadrature)[em[:,None],qm])
        self.Wv=self.weights*self.rq**2
        self.Wr=self.Wv*self.inv_jac_r[:,None]**2
        self.Wmu=self.weights*(1-self.muq**2)*self.inv_jac_mu[:,None]**2
        self.center_basis=(self.element_dofs==0).astype(float)@self.B.T
        self.surface_dofs=index[-1,self.mu_space.connectivity]
        self.surface_weights=self.mu_space.weights.reshape(self.nmu_elements,self.quadrature)*radius**2
        self.surface_mu=self.mu_space.points.reshape(self.nmu_elements,self.quadrature)
        self.surface_B=self.mu_space.value
        # One fixed compressed assembly map, including the center congruence.
        a=self.element_dofs[:,:,None];b=self.element_dofs[:,None,:]
        pairs=np.broadcast_to(a,(*self.element_dofs.shape,self.element_dofs.shape[1]))*self.ndof+np.broadcast_to(b,(*self.element_dofs.shape,self.element_dofs.shape[1]))
        keys,self.assembly_map=np.unique(pairs.ravel(),return_inverse=True)
        self.indices=(keys%self.ndof).astype(np.int32)
        counts=np.bincount(keys//self.ndof,minlength=self.ndof)
        self.indptr=np.r_[0,np.cumsum(counts)].astype(np.int32)
        self.nnz=len(keys)
        # Surface local matrices use the same CSR pattern as adjacent volume elements.
        skey=(self.surface_dofs[:,:,None]*self.ndof+self.surface_dofs[:,None,:]).ravel()
        self.surface_assembly_map=np.searchsorted(keys,skey)
        if not np.array_equal(keys[self.surface_assembly_map],skey):
            raise RuntimeError('Surface sparsity mismatch.')
        self.volume=float(np.sum(self.Wv))
        self.moment_load=self.assemble_vector(self.Wv@self.B)

    def full(self,x):
        x=np.asarray(x)
        T=np.empty(self.shape,dtype=x.dtype)
        T[0]=x[0];T[1:]=x[1:].reshape((self.nr_nodes-1,self.nmu_nodes),order='F')
        return T

    def reduce_nodal(self,T):
        T=np.asarray(T)
        return np.r_[T[0,0],T[1:].ravel(order='F')]

    def restrict_load(self,R):
        R=np.asarray(R)
        return np.r_[np.sum(R[0]),R[1:].ravel(order='F')]

    def injection(self):
        return sparse.csr_matrix((np.ones(self.nr_nodes*self.nmu_nodes),
            (np.arange(self.nr_nodes*self.nmu_nodes),self.index.ravel(order='F'))),
            shape=(self.nr_nodes*self.nmu_nodes,self.ndof))

    def evaluate(self,x,gradients=False):
        local=np.asarray(x)[self.element_dofs]
        delta=local-local[:,:1]
        values=local[:,:1]+delta@self.B.T
        if not gradients:return values
        return values,(delta@self.Dr.T)*self.inv_jac_r[:,None],(delta@self.Dmu.T)*self.inv_jac_mu[:,None]

    def surface(self,x):
        local=np.asarray(x)[self.surface_dofs]
        return local[:,:1]+(local-local[:,:1])@self.surface_B.T

    def sample(self,x,r,mu,derivative=None):
        T=self.full(x)
        Br=self.r_space.evaluation(r,derivative=derivative=='r')
        Bm=self.mu_space.evaluation(mu,derivative=derivative=='mu')
        return Br@T@Bm.T

    def quad_tensor(self,element_values):
        return np.asarray(element_values).reshape((self.nr_elements,self.nmu_elements,
            self.quadrature,self.quadrature),order='F').transpose((0,2,1,3)).reshape(
                (self.nr_elements*self.quadrature,self.nmu_elements*self.quadrature))

    def tensor_to_elements(self,values):
        return np.asarray(values).reshape((self.nr_elements,self.quadrature,
            self.nmu_elements,self.quadrature)).transpose((0,2,1,3)).reshape(
                (self.nr_elements*self.nmu_elements,self.quadrature**2),order='F')

    def assemble_vector(self,local):
        return np.bincount(self.element_dofs.ravel(),weights=np.asarray(local).ravel(),minlength=self.ndof)

    def assemble_surface_vector(self,local):
        return np.bincount(self.surface_dofs.ravel(),weights=np.asarray(local).ravel(),minlength=self.ndof)

    def assemble_matrix(self,local,surface=None):
        data=np.bincount(self.assembly_map,weights=np.asarray(local).ravel(),minlength=self.nnz)
        if surface is not None:
            data+=np.bincount(self.surface_assembly_map,weights=np.asarray(surface).ravel(),minlength=self.nnz)
        return sparse.csr_matrix((data,self.indices,self.indptr),shape=(self.ndof,self.ndof))

    @staticmethod
    def weighted_gram(B,coefficient):
        return np.einsum('qa,eq,qb->eab',B,coefficient,B,optimize=True)

    def laser_flux(self,power=6.,split=.5,waist_ratio=.8):
        mu=self.surface_mu
        w=np.exp(-2*(1-mu**2)/waist_ratio**2)
        plus=w*np.maximum(mu,0);minus=w*np.maximum(-mu,0)
        return power/(2*np.pi)*(split*plus/np.sum(self.surface_weights*plus)+
                         (1-split)*minus/np.sum(self.surface_weights*minus))
