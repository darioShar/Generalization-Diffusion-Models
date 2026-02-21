import torch
import torch.optim as optim
from models.MLP import MLPModel
from models import unet_model
import generative_methods.diffusion as diffusion

from data.data import CurrentDatasetInfo, StateSpace


''' This function should return an object which implements the following functions:

training_losses - returns the training losses of the model. Its arguments are:
    models - a list of trained models
    x_start - the starting point of the trajectory
    model_kwargs - a dictionary of keyword arguments to pass to the model
    **kwargs - additional keyword arguments

sample - returns a sample trajectory from the model. Its arguments are:
    models - a list of trained models
    shape - the shape of the data to generate
    **kwargs - additional keyword arguments
    
'''
def init_method_ddpm(p):
    chosen_gen_model = p['method']
    if chosen_gen_model != 'diffusion':
        raise ValueError(
            f"Only method='diffusion' is supported in this repository. Got: {chosen_gen_model}."
        )
    return diffusion.DiffusionProcess(device=p['device'], **p[chosen_gen_model])



''' 
This function should return a neural network model object.
The model object can be initialized with the parameters in the dictionary p.
The model object should be moved to the device specified in p['device']

You can retrieve the modality of the data and the state space of the data using the CurrentDatasetInfo class.
The modality of the data can be accessed using CurrentDatasetInfo.modality
The state space of the data can be accessed using CurrentDatasetInfo.state_space
'''
def init_model(p):
    state_space = CurrentDatasetInfo.state_space
    
    assert state_space == StateSpace.CONTINUOUS, 'only continuous state space supported in our example file'
    model = None
    arch = p['model']['architecture']
    print('Initializing model with architecture {}'.format(arch))
    if arch == 'mlp':
        model = MLPModel(p)
    elif arch == 'transformer':
        assert False, 'transformer model only implemented for discrete data'
        
    elif p['model']['architecture'] == 'vae':
        from models.VAE import VAESimple
        image_size = p['data']['image_size']
        model = VAESimple(
            shape = (1, image_size, image_size),
            device=p['device'],
            **p['model']['vae'])
        
    elif p['model']['architecture'] == 'unet':
        print('Using {} implementation'.format(p['model']['unet']['model_type']))
        if p['model']['unet']['model_type'] == 'ddpm':
            model = unet_model(p)
        else:
            raise ValueError('model type {} not recognized'.format(p['model']['unet']['model_type']))
    else:
        raise ValueError('model architecture {} not recognized'.format(p['model']['architecture']))
    
    assert model is not None, 'model could not be initialized with architecture = {}'.format(p['model']['architecture'])
    
    return model.to(p['device'])


''' 
This function should return an optimizer object.
The optimizer object can be initialized with the parameters in the dictionary p.
'''
def init_optimizer(p, model):
    optimizer = None
    if p['optim']['optimizer'] == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=p['optim']['lr'])
    elif p['optim']['optimizer'] == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=p['optim']['lr'])
    elif p['optim']['optimizer'] == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=p['optim']['lr'], momentum=p['optim']['momentum'] if 'momentum' in p['optim'] else 0.)
    elif p['optim']['optimizer'] == 'sgld':
        from torch_sgld import SGLD
        optimizer = SGLD(model.parameters(), lr=p['optim']['lr'], momentum=p['optim']['momentum'], temperature=p['optim']['temperature'])
    else:
        raise ValueError('optimizer {} not recognized'.format(p['optim']['optimizer']))
    return optimizer


''' 
This function should return a learning schedule object.
The learning schedule object can be initialized with the parameters in the dictionary p.
'''
def init_learning_schedule(p, optim):
    if p['optim']['schedule'] is None:
        return None
    
    if p['optim']['schedule'] == 'steplr':
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optim,
                                                    step_size= p['optim']['lr_step_size'], 
                                                    gamma= p['optim']['lr_gamma'], 
                                                    last_epoch=-1)
    else: 
        raise ValueError('learning schedule {} not recognized or implemented'.format(p['optim']['schedule']))
    return lr_scheduler

''' 
This function should return a dictionary of models, optimizers and learning schedules.
The keys of the dictionaries should be the names of the models, optimizers and learning schedules.
The values should be the corresponding objects.

We use this dictionnary structure because some generative methods require multiple models.
'''
def init_models_optmizers_ls(p):
    model = init_model(p)
    optimizer = init_optimizer(p, model)
    learning_schedule = init_learning_schedule(p, optimizer)
    
    models = {'default': model}
    optimizers = {'default': optimizer}
    learning_schedules = {'default': learning_schedule}
    return models, optimizers, learning_schedules
