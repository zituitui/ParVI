import torch
from ._funcs import kernel_func, gaussian_stein_kernel, C_lambda_matrix

class KSDD(object):
    def __init__(self, opts, init_particles, init_mass) -> None:
        super().__init__()
        self.knType = 'rbf'
        self.bwType = 'fix'
        self.bwVal = opts.bwVal
        self.particles = init_particles
        self.mass = init_mass
        #accelerate needed
        self.v_old = None
        #rieman needed
        self.particles_last=None
        self.y=None

    @classmethod
    def get_vector_field(cls, particles: torch.Tensor, mass, grads, bw_h):
        score = grads
        g_kernel = gaussian_stein_kernel(particles.detach(), particles, score.detach(), score, bw_h)
        loss = torch.matmul(mass, g_kernel).sum()
        loss.backward()
        return particles.grad
        
    def one_step_update(self, step_size = None, grad_fn = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        vector_field = KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
        with torch.no_grad():
            self.particles -= step_size * vector_field
        self.particles.requires_grad = False
        self.particles.grad.zero_()
    
    def one_step_update_accelerated(self, step_size = None, grad_fn = None, **kw):
        self.particles.requires_grad = True
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
        negative_nabla_u  = (-1.) * KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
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
           # self.particles += step_size * vector_field
        self.particles.requires_grad = False
        self.particles.grad.zero_()

    
    def one_step_update_accelerated_rieman(self, step_size = None, grad_fn = None, **kw):
        if self.particles_last is None:
            self.particles.requires_grad = True
            grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
            _, _, bw_h = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = True)
            vector_field = (-1.) * KSDD.get_vector_field(self.particles, self.mass, grads, bw_h)
            self.particles.requires_grad = False
            self.particles.grad.zero_()
            self.particles_last = self.particles
            self.particles += step_size * vector_field     
            self.y = self.particles
        else:
            self.y.requires_grad = True
            grads = grad_fn(self.y) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.y)
            _, _, bw_h = kernel_func(self.y, self.knType, self.bwType, self.bwVal, bw_only = True)
            vector_field = (-1.) * KSDD.get_vector_field(self.y, self.mass, grads, bw_h)
            self.y.requires_grad = False
            self.y.grad.zero_()
            particles_last = self.particles_last.clone()
            self.particles_last = self.particles.clone()
            self.particles = self.y + step_size * vector_field
            rieman = None
            if kw['AccType'] in ['wag']:
                k = kw['k']
                rieman = (k-1.0)/k*(self.y-particles_last) + (k + kw['alpha_wag']-2.0)/k *step_size * vector_field
            else:
                rieman = kw['alpha_wnes']*(self.particles - particles_last)
            self.y = self.particles + rieman

    def one_step_update_accelerated_KWAIG(self, step_size = None, grad_fn = None, **kw):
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
    
    def one_step_update_accelerated_SAIG(self, step_size = None, grad_fn = None, **kw):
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
    

    def get_state(self):
        return self.particles, self.mass