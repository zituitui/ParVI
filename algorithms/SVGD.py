import torch
from ._funcs import kernel_func

class SVGD(object):
    def __init__(self, opts, init_particles, init_mass) -> None:
        super().__init__()
        self.knType = opts.knType
        self.bwType = opts.bwType
        self.bwVal = opts.bwVal
        self.particles = init_particles
        self.mass = init_mass

        #accelerate needed
        self.v_old = None
        #rieman needed
        self.particles_last=None
        self.y=None

    @classmethod
    def get_vector_field(cls, mass, grads, kernel, nabla_kernel):
        grad_part = torch.matmul(kernel, mass[:, None] * grads)
        repulsive_part = (nabla_kernel * mass[:, None, None]).sum(0)
        return grad_part + repulsive_part

    def one_step_update(self, step_size = None, grad_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        self.particles += step_size * SVGD.get_vector_field(
            self.mass, grads, kernel, nabla_kernel
        )

    def one_step_update_accelerated(self, step_size = None, grad_fn = None, **kw):
        grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        negative_nabla_u = SVGD.get_vector_field(self.mass, grads, kernel, nabla_kernel)
        
        if self.v_old is None:
            self.v_old = negative_nabla_u
            self.particles += step_size * negative_nabla_u
        else:
            #this turn
            new_v = (1.0 - kw['gamma'] * kw["step_size_accelerate"]) * self.v_old + kw["step_size_accelerate"] * negative_nabla_u
            self.particles += step_size * new_v
            #next turn
            self.v_old = new_v
    
    def one_step_update_accelerated_rieman(self, step_size = None, grad_fn = None, **kw):
        # grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
        # kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
        # negative_nabla_u = SVGD.get_vector_field(self.mass, grads, kernel, nabla_kernel)
        
        if self.particles_last is None:
            grads = grad_fn(self.particles) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.particles)
            kernel, nabla_kernel, _ = kernel_func(self.particles, self.knType, self.bwType, self.bwVal, bw_only = None)
            negative_nabla_u = SVGD.get_vector_field(self.mass, grads, kernel, nabla_kernel)
            self.particles_last = self.particles
            self.particles += step_size * negative_nabla_u     
            self.y = self.particles
        else:
            grads = grad_fn(self.y) * kw['annealing'] if 'annealing' in kw.keys() else grad_fn(self.y)
            kernel, nabla_kernel, _ = kernel_func(self.y, self.knType, self.bwType, self.bwVal, bw_only = None)
            negative_nabla_u = SVGD.get_vector_field(self.mass, grads, kernel, nabla_kernel)
            particles_last = self.particles_last.clone()
            self.particles_last = self.particles.clone()
            self.particles = self.y + step_size * negative_nabla_u
            rieman = None
            if kw['AccType'] in ['wag']:
                k = kw['k']
                rieman = (k-1.0)/k*(self.y-particles_last) + (k + kw['alpha_wag']-2.0)/k *step_size * negative_nabla_u
            else:
                rieman = kw['alpha_wnes']*(self.particles - particles_last)
            self.y = self.particles + rieman

    def get_state(self):
        return self.particles, self.mass
        
    