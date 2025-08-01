import torch
from algorithms.BLOB import BLOB
from algorithms.BLOBCA import BLOBCA
from ._funcs import kernel_func, safe_log, duplicate_kill_particles, duplicate_kill_particles_accelerate, C_lambda_matrix,normalize
import numpy as np

class BLOBDK(BLOB):
    def __init__(self, opts, init_particles, init_mass) -> None:
        super().__init__(opts, init_particles, init_mass)

    def one_step_update(self, step_size = None, alpha = None, grad_fn = None, potential_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        potential = potential_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        self.particles += step_size * BLOB.get_vector_field(
            self.mass, grads, kernel, nabla_kernel
        )
        avg_first_variation = BLOBCA.get_avg_first_variation(self.mass, potential, kernel)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size), mode = 'parallel')

    def one_step_update_accelerated(self, step_size = None, alpha = None, grad_fn = None, potential_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        potential = potential_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        negative_nabla_u = BLOB.get_vector_field(self.mass, grads, kernel, nabla_kernel)

        if self.v_old is None:
            self.v_old = negative_nabla_u
            self.particles += step_size * negative_nabla_u
        else:
            #this turn
            new_v = (1.0 - kw['gamma'] * kw["step_size_accelerate"]) * self.v_old + kw["step_size_accelerate"] * negative_nabla_u
            self.particles += step_size * new_v
            #next turn
            self.v_old = new_v

        # Duplicate/Kill operation
        avg_first_variation = BLOBCA.get_avg_first_variation(self.mass, potential, kernel)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        #self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size), mode = 'parallel')
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                             v=self.v_old, mode = 'parallel')


    def one_step_update_accelerated_KWAIG(self, step_size = None, grad_fn = None,alpha = None,potential_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        potential = potential_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        negative_nabla_u = BLOB.get_vector_field(self.mass, grads, kernel, nabla_kernel)
        
        if self.v_old is None:
            self.v_old = negative_nabla_u
            self.particles += step_size * negative_nabla_u
        else:
            M = self.particles.size()[0]
            N = self.particles.size()[1]
            # calculate m_k ,mean of x w.r.t. mass
            weighted_X = torch.mul(self.particles, self.mass.unsqueeze(1))
            weighted_sum = torch.sum(weighted_X, dim=0)
            weighted_total = torch.sum(self.mass)
            m_k = weighted_sum / weighted_total
            #calculate C matrix
            C_matrix = C_lambda_matrix(particles = self.particles, mass= self.mass,Lambda = kw['Lambda'], m_k=m_k)
            #calculate second term
            VVT = torch.bmm(self.v_old.unsqueeze(2), self.v_old.unsqueeze(1))
            weights = self.mass.unsqueeze(1).unsqueeze(2)
            weighted_VVT = VVT * weights
            E_VVT = torch.sum(weighted_VVT, dim=0) / torch.sum(weights)
            E_VVT = E_VVT / M
            X_minus_EX = self.particles - m_k
            M_EVVT = E_VVT.repeat(M, 1, 1)
            MN1_X_minus_EX = X_minus_EX.unsqueeze(2)
            second_term = torch.bmm(M_EVVT,MN1_X_minus_EX)
            second_term = torch.squeeze(second_term)
            second_term = torch.nn.functional.normalize(second_term, p=2, dim=1)

            # calculate new v
            new_v = (1.0 - kw['gamma'] * kw['step_size_accelerate']) * self.v_old  \
            - kw['step_size_accelerate'] * second_term + kw['step_size_accelerate'] * negative_nabla_u 

            #updata x and store v
            self.particles += step_size * torch.matmul(self.v_old, C_matrix)
            self.v_old = new_v
        
        # Duplicate/Kill operation
        avg_first_variation = BLOBCA.get_avg_first_variation(self.mass, potential, kernel)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        #self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size), mode = 'parallel')
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                             v=self.v_old, mode = 'parallel')

    def one_step_update_accelerated_SAIG(self, step_size = None, grad_fn = None, alpha = None, potential_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        potential = potential_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        negative_nabla_u = BLOB.get_vector_field(self.mass, grads, kernel, nabla_kernel)
        
        if self.v_old is None:
            self.v_old = negative_nabla_u
            self.particles += step_size * negative_nabla_u
        else:
            M = self.particles.size()[0]
            N = self.particles.size()[1]
            # calculate second term
            V = self.v_old
            #print(V.size())
            VT_V = torch.mm(V, V.t())
            #print(VT_V.size())
            VT_V = VT_V.reshape(M, M, 1)
            VT_VnablaK = torch.mul(VT_V, nabla_kernel)
            weights = self.mass.unsqueeze(0).unsqueeze(2)
            weighted_VVT = VT_VnablaK * weights
            E_VT_VnablaK = torch.sum(weighted_VVT, dim=1) / torch.sum(weights)
            E_VT_VnablaK = torch.nn.functional.normalize(E_VT_VnablaK, p=2, dim=1)
            
            # calculate update x term
            EK = torch.mv(kernel, self.mass).unsqueeze(1)
            # print(EK.size())
            # calculate new v
            new_v = (1.0 - kw['gamma'] * kw['step_size_accelerate']) * self.v_old  \
            - kw['step_size_accelerate'] * E_VT_VnablaK + kw['step_size_accelerate'] * negative_nabla_u 

            #updata x and store v
            self.particles += step_size * torch.mul(self.v_old,EK)
            self.v_old = new_v

        # Duplicate/Kill operation
        avg_first_variation = BLOBCA.get_avg_first_variation(self.mass, potential, kernel)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        #self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size), mode = 'parallel')
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                             v=self.v_old, mode = 'parallel')