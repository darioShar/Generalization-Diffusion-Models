from torch.utils.data import DataLoader, TensorDataset
import os

from manage.files import FileHandler
from data.data import get_dataset, CurrentDatasetInfo, Modality
from manage.generation import GenerationManager
from manage.training import TrainingManager
from evaluate.EvaluationManager import EvaluationManager
from manage.setup import _get_device, _set_seed

from ddpm_init import init_method_ddpm, init_models_optmizers_ls

import argparse
import torch
import torch.multiprocessing as mp
mp.set_sharing_strategy('file_system')

def initialize_experiment(p):
    
    # initialize gpu backend
    print('Initializing GPU configuration...')
    device = _get_device()
    p['device'] = device
    print('Device set to', device)

    if p['seed'] is not None:
        _set_seed(p['seed'], p['device'])

    print('Done')
    
    # initialize logger
    print('Initializing logger...', end='')
    logger = None # implement your own logger
    print('Done')

    print('Loading data...')
    dataset_files, test_dataset_files, modality, state_space, has_labels = get_dataset(p)
    
    if ('load_dataset_to_gpu' in p['run']) and p['run']['load_dataset_to_gpu']:
        print('Loading dataset to GPU...', end='')
        class _TensorOnlyDataset(torch.utils.data.Dataset):
            def __init__(self, data):
                self.data = data

            def __len__(self):
                return self.data.shape[0]

            def __getitem__(self, idx):
                return self.data[idx]

        def load_dataset_to_gpu(dataset):
            all_imgs = []
            if has_labels:
                all_labels = []
                for img, lbl in dataset:
                    all_imgs.append(img)
                    all_labels.append(lbl)
            else:
                for img in dataset:
                    all_imgs.append(img)
            all_imgs = torch.stack(all_imgs)

            device = torch.device(p['device'])
            all_imgs = all_imgs.to(device, non_blocking=True)
            if has_labels:
                all_labels = torch.tensor(all_labels, dtype=torch.long, device=device)
                return TensorDataset(all_imgs, all_labels)

            return _TensorOnlyDataset(all_imgs)
        gpu_dataset_files = load_dataset_to_gpu(dataset_files)
        gpu_test_dataset_files = load_dataset_to_gpu(test_dataset_files)
        data = DataLoader(
            gpu_dataset_files,
            batch_size=p['training']['batch_size'], 
            shuffle=True, 
            num_workers=0,
            pin_memory=False
        )
        test_data = DataLoader(
            gpu_test_dataset_files,
            batch_size=p['training']['batch_size'], 
            shuffle=True, 
            num_workers=0,
            pin_memory=False
        )
        print('Done')
    else:
        use_pin_memory = p['device'].type == 'cuda'
        data = DataLoader(dataset_files, 
                        batch_size=p['training']['batch_size'], 
                        shuffle=True, 
                        num_workers=p['training']['num_workers'],
                        pin_memory=use_pin_memory
                        )
        test_data = DataLoader(test_dataset_files,
                                batch_size=p['training']['batch_size'],
                                shuffle=True,
                                num_workers=p['training']['num_workers'],
                                pin_memory=use_pin_memory
                            )

    

        
    
    # set the current dataset info
    CurrentDatasetInfo.set_dataset_info(
                modality = modality, 
                state_space = state_space,
                has_labels=has_labels
    )
    print('Data modality:{}, state_space:{}, labels={}'.format(modality, state_space, has_labels))
    print('Done')


    is_image_dataset = (CurrentDatasetInfo.modality == Modality.IMAGE)
    print('Preparing evaluation directories...', end='')        
    # prepare the evaluation directories
    file_handler = FileHandler(
        exp_name=None,
        eval_name=None,
    )
    gen_data_path, real_data_path, real_test_data_path = file_handler.prepare_data_directories(
        p,
        dataset_files, 
        test_dataset_files,
        is_image_dataset= is_image_dataset,
        generated_data_prefix = '_'.join([
            f'bs_{p["optim"]["optimizer"]}',
            f'bs_{p["training"]["batch_size"]}',
            f'lr_{p["optim"]["lr"]}',
            f'_{p["data"]["n_samples"]}',
        ]),
    )
    print('Done')

    # initialize models, optimizers and learning schedules. They are stored in dictionnaries, in case we need to manage multiple models.
    print('Initializing models, optimizers and learning schedules...')
    models, optimizers, learning_schedules = init_models_optmizers_ls(p)
    for name, model in models.items():
        try:
            models[name] = torch.compile(model, backend="inductor")
        except Exception as err:
            print(f'Warning: could not compile model {name}, using eager mode ({err}).')
            models[name] = model
    print('Done')


    # initialize geenrative method
    print('Initializing generative method...', end='')
    method = init_method_ddpm(p)
    print('Done')

    # intialize generation manager
    print('Initialzing generation manager...', end='')
    # these kwargs will be passed to the 'sample' function of the generative method
    gen_kwargs = p['eval'][p['method']]
    gen_manager = GenerationManager(method, 
                                dataloader=data, 
                                is_image = is_image_dataset,
                                fp16 = p['run']['fp16'],
                                **gen_kwargs)
    print('Done')

    # run evaluation on train or test data
    print('Initializing evaluation manager...', end='')
    eval = EvaluationManager(
            method=method,
            gen_manager=gen_manager,
            dataloader=data, # or test_data
            test_dataloader=test_data,
            verbose=True, 
            logger = logger,
            data_to_generate = p['eval']['data_to_generate'],
            batch_size = p['eval']['batch_size'],
            modality = modality,
            state_space = state_space,
            has_labels=has_labels,
            gen_data_path=gen_data_path,
            real_data_path=real_data_path,
            real_test_data_path=real_test_data_path,
            fp16 = p['run']['fp16'],
    )
    print('Done')

    print('Initializing training manager...', end='')
    train_kwargs = p['training'][p['method']]
    trainer = TrainingManager(models,
                data,
                method,
                optimizers,
                learning_schedules,
                eval,
                logger=logger,
                p=p,
                dataset_with_labels=has_labels,
                eval_freq = p['run']['eval_freq'],
                checkpoint_freq = p['run']['checkpoint_freq'],
                fp16 = p['run']['fp16'],
                **train_kwargs
                )
    print('Done')
    
    return trainer, logger, file_handler, models, optimizers, learning_schedules, method, eval, gen_manager



def print_dict(d, indent = 0):
    for k, v in d.items():
        if isinstance(v, dict):
            print('\t'*indent, k, '\t:')
            print_dict(v, indent + 1)
        else:
            print('\t'*indent, k, ':', v)
            
            
# These parameters should be changed for this specific run, before objects are loaded
def update_parameters_before_loading(p, args):
    
    if args.eval_batch_size is not None:
        p['eval']['batch_size'] = args.eval_batch_size
    
    if args.fp16:
        p['run']['fp16'] = True
    
    if args.run_id is not None:
        p['run']['id'] = args.run_id
    
    if args.method is not None:
        p['method'] = args.method
    
    method = p['method']
    
    if args.steps is not None:
        p['run']['steps'] = args.steps
    
    if args.eval is not None:
        p['run']['eval_freq'] = args.eval

    if args.check is not None:
        p['run']['checkpoint_freq'] = args.check
    
    if args.train_reverse_steps is not None:
        p[method]['reverse_steps'] = args.train_reverse_steps
    
    if args.set_seed is not None:
        p['seed'] = args.set_seed

    if args.random_seed is not None:
        p['seed'] = None

    if args.reverse_steps is not None:
        p['eval'][method]['reverse_steps'] = args.reverse_steps
        
    if args.inner_loop is not None:
        p['eval'][method]['inner_loop'] = args.inner_loop
   
    if args.deterministic:
        p['eval'][method]['deterministic'] = True
    
    if args.num_workers is not None:
        p['training']['num_workers'] = args.num_workers

    if args.generate is not None:
        p['eval']['data_to_generate'] = args.generate
        assert args.generate <= p['eval']['real_data'], 'Must have more real data stored that number of data points to generate'
    
    # will do the neceassary changes after loading
    if args.batch_size is not None:
        p['training']['batch_size'] = args.batch_size
        
    if args.optim is not None:
        p['optim']['optimizer'] = args.optim
    
            
    if args.momentum is not None:
        p['optim']['momentum'] = args.momentum
    
    if args.temperature is not None:
        p['optim']['temperature'] = args.temperature
    
    
    if args.lr is not None:
        p['optim']['lr'] = args.lr
    
    if args.lr_steps is not None:
        p['optim']['lr_steps'] = args.lr_steps
    
    if args.lr_schedule is not None:
        if args.lr_schedule == 'None':
            p['optim']['schedule'] = None
        else:
            p['optim']['schedule'] = args.lr_schedule

    # Data
    if args.dataset is not None:
        p['data']['dataset'] = args.dataset
    
    if args.nsamples is not None:
        p['data']['n_samples'] = args.nsamples
        
    if args.dimension is not None:
        p['data']['d'] = args.dimension
        
    if args.load_dataset_to_gpu:
        p['run']['load_dataset_to_gpu'] = args.load_dataset_to_gpu
    
    # model architecture
    if args.arch is not None:
        p['model']['architecture'] = args.arch
    
    arch = p['model']['architecture']
    # MLP
    if arch == 'mlp':
        if args.blocks is not None:
            p['model']['mlp']['nblocks'] = args.blocks

        if args.units is not None:
            p['model']['mlp']['nunits'] = args.units

        if args.t_embedding_type is not None:
            p['model']['mlp']['time_emb_type'] = args.t_embedding_type

        if args.t_embedding_size is not None:
            p['model']['mlp']['time_emb_size'] = args.t_embedding_size

    # UNet
    if arch == 'unet':
        if args.model_type is not None:
            p['model']['unet']['model_type'] = args.model_type

        if args.attn_resolutions is not None:
            p['model']['unet']['attn_resolutions'] = args.attn_resolutions

        if args.channel_mult is not None:
            p['model']['unet']['channel_mult'] = args.channel_mult

        if args.dropout is not None:
            p['model']['unet']['dropout'] = args.dropout

        if args.model_channels is not None:
            p['model']['unet']['model_channels'] = args.model_channels

        if args.num_heads is not None:
            p['model']['unet']['num_heads'] = args.num_heads

        if args.num_res_blocks is not None:
            p['model']['unet']['num_res_blocks'] = args.num_res_blocks

        if args.learn_variance is not None:
            p['model']['unet']['learn_variance'] = args.learn_variance

    # Transformer
    if arch == 'transformer':
        if args.time_hidden_dim is not None:
            p['model']['transformer']['time_hidden_dim'] = args.time_hidden_dim

        if args.d_model is not None:
            p['model']['transformer']['d_model'] = args.d_model

        if args.nhead is not None:
            p['model']['transformer']['nhead'] = args.nhead

        if args.num_layers is not None:
            p['model']['transformer']['num_layers'] = args.num_layers

        if args.dim_feedforward is not None:
            p['model']['transformer']['dim_feedforward'] = args.dim_feedforward

        if args.transformer_dropout is not None:
            p['model']['transformer']['dropout'] = args.transformer_dropout
    
    if arch == 'vae':
        if args.vae_nunits is not None:
            p['model']['vae']['nunits'] = args.vae_nunits

        if args.vae_nblocks is not None:
            p['model']['vae']['nblocks'] = args.vae_nblocks

        if args.vae_latent_dim is not None:
            p['model']['vae']['latent_dim'] = args.vae_latent_dim

    if args.stop_lower_loss_threshold is not None:
        p['training']['stop_lower_loss_threshold'] = args.stop_lower_loss_threshold
    
    if args.load_eval_epoch_from_file is not None:
        # load the csv in a dataframe 
        # check if the file exists
        if not os.path.exists(args.load_eval_epoch_from_file):
            raise FileNotFoundError(f"File {args.load_eval_epoch_from_file} does not exist.")
        # load the csv file
        import pandas as pd
        df = pd.read_csv(args.load_eval_epoch_from_file)
        batch_size = p['training']['batch_size']
        nsamples = p['data']['n_samples']
        lr = p['optim']['lr']
        # retrieve 'first_epochs' column with the right batch, sample, lr
        epoch = df[(df['p_training_batch_size'] == batch_size) \
            & (df['p_data_n_samples'] == nsamples) \
                & (df['p_optim_lr'] == lr)]['first_epochs']
        if epoch.empty:
            raise ValueError(f"No matching epoch found for batch_size={batch_size}, nsamples={nsamples}, lr={lr}.")
        epoch = epoch.values[0] if not epoch.empty else None
        import numpy as np
        p['run']['steps'] = np.ceil(epoch / 200) * 200
        p['run']['eval_freq'] = np.ceil(epoch / 200) * 200

    
    return p


# change some parameters for the run.
# These parameters should act on the objects already loaded from the previous runs
def update_experiment_after_loading(
    p, 
    optimizers,
    learning_schedules,
    init_learning_schedule,
    args,
    update_optimizer_lr = True):
    # scheduler
    schedule_reset = False 
    if args.lr is not None:
        schedule_reset = True
        for optim in optimizers.values():
            if update_optimizer_lr:
                for param_group in optim.param_groups:
                    param_group['lr'] = args.lr
            p['optim']['lr'] = args.lr
    if args.lr_steps is not None:
        schedule_reset = True
        p['optim']['lr_steps'] = args.lr_steps
    if schedule_reset:
        for k, ls in learning_schedules.items():
            ls = init_learning_schedule(p, optimizers[k])
            learning_schedules[k] = ls # redundant?



# some additional logging 
def additional_logging(
    p,
    logger,
    trainer,
    fh,
    args):
    # logging job id
    if (logger is not None) and (args.job_id is not None):
        logger.log('job_id', args.job_id)
    
    # logging hash parameter
    if (logger is not None):
        logger.log('hash_parameter', fh.exp_name(p))
    
    # logging hash eval
    if (logger is not None):
        logger.log('hash_eval', fh.eval_name(p))
    
    # starting epoch and batch
    if (logger is not None):
        logger.log('starting_epoch', trainer.epochs)
        logger.log('starting_batch', trainer.total_steps)


# define and parse the arguments
def parse_args():
    parser = argparse.ArgumentParser()

    # method to choose used
    parser.add_argument("--method", help='generative method to use', default=None, type=str)

    parser.add_argument('--fp16', help='Use 16 bit floating point', action='store_true', default=False)    
    parser.add_argument('--run_id', help='run id', default=None, type=int)
    
    
    # EXPERIMENT parameters, specific to TRAINING
    parser.add_argument("--config", help='config file to use', type=str, required=True)
    parser.add_argument("--name", help='name of the experiment. Defines save location: ./models/name/', type=str, required=True)
    parser.add_argument('--steps', help='steps', default=None, type = int)
    parser.add_argument('-r', "--resume", help="resume existing experiment", action='store_true', default=False)
    parser.add_argument('--resume_steps', help='steps from which to resume', default = None, type=int)
    parser.add_argument('--from_pretrained', help='load pretrained weights', default=None, type = str)
    parser.add_argument('--eval', help='evaluation frequency', default=None, type = int)
    parser.add_argument('--check', help='checkpoint frequency', default=None, type = int)
    parser.add_argument('--n_max_batch', help='max batch per epoch (to speed up testing)', default=None, type = int)
    parser.add_argument('--train_reverse_steps', help='number of diffusion steps used for training', default=None, type = int)
    parser.add_argument('--num_workers', help='number of workers for dataloader', default=None, type = int)

    parser.add_argument('--set_seed', help='set random seed', default = None, type=int)
    parser.add_argument('--random_seed', help='set random seed to a random number', action = 'store_true', default=None)

    parser.add_argument('--log', help='activate logging to neptune', action='store_true', default=False)
    parser.add_argument('--job_id', help='slurm job id', default=None, type = str)

    
    # EXPERIMENT parameters, specific to EVALUATION
    parser.add_argument('--force_ema_eval', help='evaluate only ema models', action='store_true', default = False)
    parser.add_argument('--ema_eval', help='evaluate all ema models', action='store_true', default = False)
    parser.add_argument('--no_ema_eval', help='dont evaluate ema models', action='store_true', default = False)
    parser.add_argument('--generate', help='how many images/datapoints to generate', default = None, type = int)
    parser.add_argument('--reset_eval', help='reset evaluation metrics', action='store_true', default = False)
    
    parser.add_argument('--reverse_steps', help='choose number of reverse_steps', default = None, type = int)
    parser.add_argument('--inner_loop', help='Number M of inner loops', default = None, type=int)
    
    parser.add_argument('--deterministic', help='use deterministic sampling', default = False, action='store_true')
    parser.add_argument('--clip', help='use clip denoised (diffusion)', default = False, action='store_true')
    
    parser.add_argument('--eval_batch_size', help='batch size for evaluation', default = None, type = int)
    
    parser.add_argument('--topo_save_dir', help='save dir for topological run', default = None, type = str)
    parser.add_argument('--load_topo_run', help='Run evaluation with saved model at the end of topological run', action='store_true', default = False)
    parser.add_argument('--topo_total_iterations', help='Number of iterations for the topological run', default = 5000, type=int)

    # DATA
    parser.add_argument('--dataset', help='choose specific dataset', default = None, type = str)
    parser.add_argument('--nsamples', help='choose the size of the dataset', default = None, type = int)
    parser.add_argument('--dimension', help='Choose data dimension', default = None, type = int)
    parser.add_argument('--load_dataset_to_gpu', help='load dataset to gpu', action='store_true', default=False)
    

    # OPTIMIZER
    parser.add_argument('--batch_size', help='choose batch size', default = None, type = int)
    
    parser.add_argument('--optim', help='choose optimizer', default = None, type = str)
    parser.add_argument('--momentum', help='choose optimizer momentum', default = None, type = float)
    parser.add_argument('--temperature', help='choose optimizer temperature (for sgld)', default = None, type = float)
    parser.add_argument('--lr', help='reinitialize learning rate', type=float, default = None)
    parser.add_argument('--lr_steps', help='reinitialize learning rate steps', type=int, default = None)
    parser.add_argument('--lr_schedule', help='set learning rate schedule', type=str, default = None)

    # MODEL
    parser.add_argument('--arch', help='choose model architecture', default = None, type = str)
    
    # MLP
    parser.add_argument('--blocks', help='choose number of blocks in mlp', default = None, type = int)
    parser.add_argument('--units', help='choose number of units in mlp', default = None, type = int)
    parser.add_argument('--t_embedding_type', help='choose time embedding type', default = None, type = str)
    parser.add_argument('--t_embedding_size', help='choose time embedding size', default = None, type = int)

    # UNet
    parser.add_argument('--model_type', help='Specify UNet model type', default=None, type=str)
    parser.add_argument('--attn_resolutions', help='Set attention resolutions for UNet', default=None, nargs='+', type=int)
    parser.add_argument('--channel_mult', help='Set channel multipliers for UNet', default=None, nargs='+', type=int)
    parser.add_argument('--dropout', help='Set dropout rate for UNet', default=None, type=float)
    parser.add_argument('--model_channels', help='Specify number of model channels in UNet', default=None, type=int)
    parser.add_argument('--num_heads', help='Set number of attention heads in UNet', default=None, type=int)
    parser.add_argument('--num_res_blocks', help='Set number of residual blocks in UNet', default=None, type=int)
    parser.add_argument('--learn_variance', help='Specify if variance is learnable', default=None, type=bool)

    # Transformer
    parser.add_argument('--time_hidden_dim', help='Set hidden dimension for time embedding in transformer', default=None, type=int)
    parser.add_argument('--d_model', help='Set model dimension for transformer', default=None, type=int)
    parser.add_argument('--nhead', help='Set number of attention heads in transformer', default=None, type=int)
    parser.add_argument('--num_layers', help='Set number of transformer layers', default=None, type=int)
    parser.add_argument('--dim_feedforward', help='Set feedforward dimension in transformer', default=None, type=int)
    parser.add_argument('--transformer_dropout', help='Set dropout rate for transformer', default=None, type=float)
    
    
    parser.add_argument('--load_eval_epoch_from_file', help='load eval epoch from file', default=None, type=str)
    parser.add_argument('--stop_lower_loss_threshold', help='stop training when some lower loss threshold is hit', default=None, type=float)
    parser.add_argument('--latest_checkpoint', help='load from latest checkpoint', action='store_true', default=False)
    
    # Display
    parser.add_argument('--output_dir', help='save generated images', default=None, type=str)
    
    # PARSE AND RETURN
    args = parser.parse_args()
    assert (args.no_ema_eval and args.ema_eval) == False, 'No possible evaluation to make'
    return args
