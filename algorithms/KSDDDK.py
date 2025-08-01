import torch
import numpy as np
from algorithms.KSDD import KSDD
from algorithms.KSDDCA import KSDDCA
from ._funcs import kernel_func, duplicate_kill_particles, duplicate_kill_particles_accelerate, C_lambda_matrix

class KSDDDK(KSDD):
    def __init__(self, opts, init_particles, init_mass) -> None:
        super().__init__(opts, init_particles, init_mass)

    def one_step_update(self, step_size = None, alpha = None, grad_fn = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        vector_field = KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
        with torch.no_grad():
            self.particles -= step_size * vector_field
        self.particles.requires_grad = False
        self.particles.grad.zero_()
        avg_first_variation = KSDDCA.get_avg_first_variation(self.particles, self.mass, grads, bw_h)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        if alpha == 0: return # keep the random seed consistent
        self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size))

    def one_step_update_accelerated(self, step_size = None, alpha = None, grad_fn = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        negative_nabla_u = (-1.) * KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
        with torch.no_grad():
            if self.v_old is None:
                self.v_old = negative_nabla_u
                self.particles += step_size * negative_nabla_u
            else:
                #this turn
                new_v = (1.0 - kw['gamma'] * kw["step_size_accelerate"]) * self.v_old + kw["step_size_accelerate"] * negative_nabla_u
                self.particles += step_size * new_v
                #next turn
                self.v_old = new_v
        self.particles.requires_grad = False
        self.particles.grad.zero_()

        # Duplicate/Kill operation
        avg_first_variation = KSDDCA.get_avg_first_variation(self.particles, self.mass, grads, bw_h)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        if alpha == 0: return # keep the random seed consistent
        # self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size))
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                              v=self.v_old, mode = 'parallel')

    def one_step_update_accelerated_KWAIG(self, step_size = None, grad_fn = None, alpha = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        negative_nabla_u  = (-1.) * KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
        with torch.no_grad():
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
            # self.particles += step_size * vector_field
        self.particles.requires_grad = False
        self.particles.grad.zero_()

        # Duplicate/Kill operation
        avg_first_variation = KSDDCA.get_avg_first_variation(self.particles, self.mass, grads, bw_h)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        if alpha == 0: return # keep the random seed consistent
        # self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size))
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                              v=self.v_old, mode = 'parallel')

    def one_step_update_accelerated_SAIG(self, step_size = None, grad_fn = None, alpha = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        negative_nabla_u  = (-1.) * KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
        with torch.no_grad():
            kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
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
                
                # calculate update x terem
                EK = torch.mv(kernel, self.mass).unsqueeze(1)
                #print(EK.size())
                # calculate new v
                new_v = (1.0 - kw['gamma'] * kw['step_size_accelerate']) * self.v_old  \
                - kw['step_size_accelerate'] * E_VT_VnablaK + kw['step_size_accelerate'] * negative_nabla_u 

                #updata x and store v
                self.particles += step_size * torch.mul(self.v_old,EK)
                self.v_old = new_v
            # self.particles += step_size * vector_field
        self.particles.requires_grad = False
        self.particles.grad.zero_()

        # Duplicate/Kill operation
        avg_first_variation = KSDDCA.get_avg_first_variation(self.particles, self.mass, grads, bw_h)
        prob_list = 1 - torch.exp( - avg_first_variation.abs() * alpha * step_size)
        if alpha == 0: return # keep the random seed consistent
        # self.particles = duplicate_kill_particles(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size))
        self.particles, self.v_old = duplicate_kill_particles_accelerate(prob_list, avg_first_variation > 0, self.particles, noise_amp = np.sqrt(2 * step_size),
                                                              v=self.v_old, mode = 'parallel')
  
