import argparse
import collections
import datetime
import os
import shutil
import time
import dataset
import mlconfig
import torch
import torch.nn as nn
import torchvision
import util
import madrys
import numpy as np
from tqdm import tqdm
from trainer import Trainer
import divert
import torch.nn.functional as F

mlconfig.register(madrys.MadrysLoss)


# General Options
parser = argparse.ArgumentParser(description='ClasswiseNoise')
parser.add_argument('--seed', type=int, default=0, help='seed')
parser.add_argument('--version', type=str, default="resnet18")
parser.add_argument('--pretrained_version', type=str, default="resnet18", help='Pre-trained surrogate model architecture')
parser.add_argument('--exp_name', type=str, default="experiment/")
parser.add_argument('--config_path', type=str, default='configs/cifar10')
parser.add_argument('--load_model', action='store_true', default=False)
parser.add_argument('--data_parallel', action='store_true', default=False)
parser.add_argument('--epoch', default=60, type=int)
parser.add_argument('--stage1_epochs', default=30, type=int, help='epochs of stage 1 (no classifier CE) in the classwise two-stage schedule')
# Datasets Options
parser.add_argument('--train_batch_size', default=64, type=int)
parser.add_argument('--eval_batch_size', default=512, type=int)
parser.add_argument('--num_of_workers', default=6, type=int, help='workers for loader')
parser.add_argument('--train_data_type', type=str, default='CIFAR10')
parser.add_argument('--train_data_path', type=str, default='datasets')
parser.add_argument('--test_data_type', type=str, default='CIFAR10')
parser.add_argument('--test_data_path', type=str, default='datasets')
# Perturbation Options
parser.add_argument('--universal_train_portion', default=0.1, type=float, help='only valid when args.use_subset is True')
parser.add_argument('--train_classifier_step', default=1, type=int)
parser.add_argument('--use_subset', action='store_true', default=False)
parser.add_argument('--perturb_type', default='classwise', choices=['classwise'], type=str, help='Perturb type')
parser.add_argument('--noise_shape', default=[10, 3, 224, 224], nargs='+', type=int, help='noise shape')
parser.add_argument('--epsilon', default=8, type=float, help='perturbation')
parser.add_argument('--num_steps', default=1, type=int, help='perturb number of steps')
parser.add_argument('--step_size', default=0.8, type=float, help='perturb step size')
parser.add_argument('--pretrained_type', type=str, default='imagenet', choices=['imagenet'])
parser.add_argument('--lr', default=0.001, type=float, help='learning rate for surrogate model')
parser.add_argument('--lambda_div', default=0.5, type=float, help='lambda divergence')


args = parser.parse_args()

if args.use_subset:
    args.universal_train_target = 'train_subset'
else:
    args.universal_train_target = 'train_dataset'

# Convert Eps
args.epsilon = args.epsilon / 255      # noise bound
args.step_size = args.step_size / 255  

# Set up Experiments - Fix datetime format to be file-system friendly
current_time = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:25] 
args.exp_name = args.exp_name + args.perturb_type + '/noise_generation_' + current_time

exp_path = args.exp_name
log_file_path = os.path.join(exp_path, args.version)
checkpoint_path = os.path.join(exp_path, 'checkpoints')
checkpoint_path_file = os.path.join(checkpoint_path, args.version)
util.build_dirs(exp_path)

logger = util.setup_logger(name=args.version, log_file=log_file_path + ".log")

# CUDA Options
logger.info("PyTorch Version: %s" % (torch.__version__))
if torch.cuda.is_available():
    torch.cuda.manual_seed(args.seed)
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    device_list = [torch.cuda.get_device_name(i) for i in range(0, torch.cuda.device_count())]
    logger.info("GPU List: %s" % (device_list))
else:
    device = torch.device('cpu')

# Load Exp Configs
config_file = os.path.join(args.config_path, args.version)+'.yaml'
config = mlconfig.load(config_file)
config['optimizer']['lr'] = args.lr
# config.set_immutable()
for key in config:
    logger.info("%s: %s" % (key, config[key]))
shutil.copyfile(config_file, os.path.join(exp_path, args.version  +'.yaml'))

def get_last_layer(model):
    """Return the final Linear classification layer for any supported architecture."""
    if hasattr(model, 'fc') and isinstance(model.fc, nn.Linear):
        return model.fc
    elif hasattr(model, 'linear') and isinstance(model.linear, nn.Linear):
        return model.linear
    elif hasattr(model, 'classifier'):
        if isinstance(model.classifier, nn.Linear):
            return model.classifier
        elif isinstance(model.classifier, nn.Sequential):
            return model.classifier[-1]
    raise ValueError(f"Cannot find final linear layer for {type(model).__name__}")

def get_feature_dim(model):
    """Get the feature dimension from different model architectures."""
    return get_last_layer(model).in_features

def get_class_centroids(model, data_loader, num_class=10, device='cuda'):
    model.eval()
    feature_dim = get_feature_dim(model)
    centroids = torch.zeros(num_class, feature_dim).to(device)
    class_counts = torch.zeros(num_class).to(device)
    
    print("Computing Class Centroids...")
    
    # For ImageNet pretrained models, use hook to extract features
    features_list = []
    def hook_fn(module, input, output):
        features_list.append(input[0].detach())
    
    handle = get_last_layer(model).register_forward_hook(hook_fn)
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader):
            images, labels = images.to(device), labels.to(device)
            features_list.clear()
            _ = model(images)
            features = features_list[0]
            
            for i in range(len(labels)):
                label = labels[i]
                centroids[label] += features[i]
                class_counts[label] += 1
    
    handle.remove()
      
    class_counts = torch.clamp(class_counts, min=1.0)
    centroids = centroids / class_counts.unsqueeze(1)
    
    return centroids.detach()

def compute_global_mean(model, loader):
    print("Computing global feature mean...")
    features_sum = 0
    total = 0
    
    # For ImageNet pretrained models, use hook to extract features
    features_list = []
    def hook_fn(module, input, output):
        features_list.append(input[0].detach())
    
    handle = get_last_layer(model).register_forward_hook(hook_fn)
    
    with torch.no_grad():
        for imgs, _ in tqdm(loader, desc="Scanning"):
            imgs = imgs.to(device)
            features_list.clear()
            _ = model(imgs)
            feats = features_list[0]
            features_sum += feats.sum(dim=0)
            total += imgs.size(0)
    
    handle.remove()
    
    feature_mu_global = (features_sum / total).detach()
    return feature_mu_global

def select_targets(feature_mu_global, candidate_targets, num_class):
    projections = torch.matmul(feature_mu_global, candidate_targets.T).squeeze(0) # [M]
    top_values, top_indices = torch.topk(torch.abs(projections), num_class)
    selected_targets = candidate_targets[top_indices] # [K, D]
    selected_projections = projections[top_indices]   # [K]
    signs = torch.sign(selected_projections).unsqueeze(1) # [K, 1]
    signs[signs == 0] = 1.0
    selected_targets = selected_targets * signs
    return selected_targets, top_indices

def universal_perturbation(args, trainer, model, criterion, optimizer, class_noise_each_epoch, ENV, data_loader, num_class):
    data_iter = iter(data_loader[args.universal_train_target])

    logger.info('=' * 20 + 'Searching Universal Perturbation' + '=' * 20)
    if hasattr(model, 'classify'):
        model.classify = True

    if isinstance(class_noise_each_epoch, np.ndarray):
        class_noise_each_epoch = torch.from_numpy(class_noise_each_epoch)
    class_noise_each_epoch = class_noise_each_epoch.to(device)  # Move noise to device

    feature_mu_global = compute_global_mean(model, data_loader[args.universal_train_target])
    feature_mu_class = get_class_centroids(model, data_loader[args.universal_train_target], num_class=num_class, device=device)

    centered_means = feature_mu_class - feature_mu_global.unsqueeze(0)
    u, s, vh = torch.linalg.svd(centered_means, full_matrices=True)

    candidate_targets = vh[num_class-1:]  # [D-K, D]
    initial_targets, topk_indices = select_targets(feature_mu_global, candidate_targets, num_class)

    attacker = divert.DIVERTPerturbation(
        feature_mu_global, num_class, initial_targets, candidate_targets, topk_indices,
        epsilon=args.epsilon, num_steps=args.num_steps,
        step_size=args.step_size, feature_dim=feature_mu_global.shape[0])

    loss_target = torch.tensor(0.0)
    loss_diverse = torch.tensor(0.0)

    for epoch_count in range(args.epoch):
        loss_classifier = torch.tensor(0.0)
        loss_delta = torch.tensor(0.0)
        loss_CE = torch.tensor(0.0)

        # Two-stage schedule: stage 1 only optimize loss_target/loss_diverse/loss_delta;
        # after that, also optimize classifier CE (trainer.train_batch) and CE loss inside update_batch_noise.
        first_stage = epoch_count < args.stage1_epochs
        for j in tqdm(range(0, args.train_classifier_step), total=args.train_classifier_step):
            try:
                (images, labels) = next(data_iter)
            except:
                data_iter = iter(data_loader[args.universal_train_target])
                (images, labels) = next(data_iter)

            images, labels = images.to(device), labels.to(device)
            # Add Class-wise Noise to each sample
            batch_noise = class_noise_each_epoch[labels]
            adv_images = torch.clamp(images + batch_noise, 0, 1)

            if not first_stage:
                model.eval()  
                for param in model.parameters():
                    param.requires_grad = False
                last_layer = get_last_layer(model)
                last_layer.requires_grad_(True)
                last_layer.train()  
                log_payload = trainer.train_batch(args, adv_images, labels, model, optimizer)
                loss_classifier = log_payload['loss']

            # Update Target after first epoch (using same noised images)
            if epoch_count > 0:
                loss_target, loss_diverse = attacker.update_attention(args, model, adv_images, labels)

        # ---------- 2) update class-wise perturbations ----------
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        for i, (images, labels) in tqdm(enumerate(data_loader[args.universal_train_target]), total=len(data_loader[args.universal_train_target])):
            images, labels = images.to(device), labels.to(device)

            # Update class-wise perturbation using attacker
            perturb_img, delta, loss_delta, loss_CE = attacker.update_batch_noise(args, model, images, labels, criterion, class_noise_each_epoch, use_ce_loss=not first_stage)

            class_noise_eta = collections.defaultdict(list)
            for k in range(len(delta)):
                class_noise_eta[labels[k].item()].append(delta[k].detach())

            for key in class_noise_eta:
                class_noise_each_epoch[key] = torch.clamp(torch.stack(class_noise_eta[key]).mean(dim=0), -args.epsilon, args.epsilon)

        logger.info('loss_classifier: {:.4f} Loss_delta: {:.4f} loss_CE: {:.4f} loss_target: {:.4f} loss_diverse: {:.4f}'.format(
            loss_classifier.item(), loss_delta.item(), loss_CE.item(), loss_target.item(), loss_diverse.item()))
        ENV['random_noise'] = class_noise_each_epoch.cpu()

        torch.cuda.empty_cache()

    return class_noise_each_epoch

def main():
    # Setup ENV
    datasets_generator = dataset.DatasetGenerator(args=args, train_batch_size=args.train_batch_size,
                                                  eval_batch_size=args.eval_batch_size,
                                                  train_data_type=args.train_data_type,
                                                  train_data_path=args.train_data_path,
                                                  test_data_type=args.test_data_type,
                                                  test_data_path=args.test_data_path,
                                                  num_of_workers=args.num_of_workers,
                                                  seed=args.seed)
                        
    logger.info('==> Loading Imagenet Pre-trained Surrogate..')
    if args.pretrained_version == 'resnet18':
        model = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).to(device)
    elif args.pretrained_version == 'resnet50':
        model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1).to(device)
    elif args.pretrained_version == 'vgg11':
        model = torchvision.models.vgg11(weights=torchvision.models.VGG11_Weights.IMAGENET1K_V1).to(device)
    elif args.pretrained_version == 'dense121':
        model = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1).to(device)
    else:
        raise ValueError('Unsupported pretrained_version: %s' % args.pretrained_version)
            
    # Determine num_class based on the dataset
    if 'CIFAR10' in args.train_data_type and 'CIFAR100' not in args.train_data_type:
        num_class = 10
    elif 'CIFAR100' in args.train_data_type:
        num_class = 100
    elif 'SVHN' in args.train_data_type:
        num_class = 10
    elif 'TinyImageNet' in args.train_data_type:
        num_class = 200
    else:
        raise ValueError("Unsupported dataset type: {}".format(args.train_data_type))

    logger.info('==> Modifying the last layer to have %d outputs..' % num_class)
    if hasattr(model, 'fc'):  # ResNet
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_class)
    elif hasattr(model, 'linear'):  
        num_ftrs = model.linear.in_features
        model.linear = nn.Linear(num_ftrs, num_class)
    elif hasattr(model, 'classifier') and hasattr(model.classifier, 'in_features'):  
        num_ftrs = model.classifier.in_features
        model.classifier = nn.Linear(num_ftrs, num_class)
    elif hasattr(model, 'classifier') and isinstance(model.classifier, nn.Sequential):  
        last_layer = model.classifier[-1]
        if isinstance(last_layer, nn.Linear):
            num_ftrs = last_layer.in_features
            model.classifier[-1] = nn.Linear(num_ftrs, num_class)
        else:
            raise ValueError(f"Expected last layer to be Linear, got {type(last_layer)}")
    model = model.to(device)

    # only train the final linear layer
    logger.info('Fine-tune the model. Freezing all layers except the final linear layer')
    for param in model.parameters():
        param.requires_grad = False
    get_last_layer(model).requires_grad_(True)

    logger.info("param size = %fMB", util.count_parameters_in_MB(model))
    optimizer = config.optimizer(filter(lambda p: p.requires_grad, model.parameters()))
    scheduler = config.scheduler(optimizer)
    criterion = config.criterion()
    if args.use_subset:  # default: False
        data_loader = datasets_generator._split_validation_set(train_portion=args.universal_train_portion,
                                                                train_shuffle=True, train_drop_last=True)
        train_target = 'train_subset'
    else:
        data_loader = datasets_generator.getDataLoader(train_shuffle=True, train_drop_last=True)
        train_target = 'train_dataset'

    trainer = Trainer(criterion, data_loader, logger, config, target=train_target)
    ENV = {'global_step': 0,
           'best_acc': 0.0,
           'curren_acc': 0.0,
           'best_pgd_acc': 0.0,
           'train_history': [],
           'eval_history': [],
           'pgd_eval_history': [],
           'genotype_list': []}

    if args.data_parallel:  # default: False
        model = torch.nn.DataParallel(model)

    if args.load_model:  # default: False
        checkpoint = util.load_model(filename=checkpoint_path_file,
                                     model=model,
                                     optimizer=optimizer,
                                     alpha_optimizer=None,
                                     scheduler=scheduler)
        ENV = checkpoint['ENV']
        trainer.global_step = ENV['global_step']
        logger.info("File %s loaded!" % (checkpoint_path_file))

    random_noise = torch.zeros(*args.noise_shape)   
    if args.perturb_type == 'classwise':
        noise = universal_perturbation(args, trainer, model, criterion, optimizer, random_noise, ENV, data_loader, num_class)
    torch.save(noise, os.path.join(args.exp_name, 'perturbation.pt'))
    logger.info(noise)
    logger.info(noise.shape)
    logger.info('Noise saved at %s' % (os.path.join(args.exp_name, 'perturbation.pt')))
    return


if __name__ == '__main__':
    for arg in vars(args):
        logger.info("%s: %s" % (arg, getattr(args, arg)))
    start = time.time()
    main()
    end = time.time()
    cost = (end - start) / 86400
    payload = "Running Cost %.2f Days \n" % cost
    logger.info(payload)
