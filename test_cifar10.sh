python main.py --train_data_type PoisonCIFAR10 \
              --test_data_type CIFAR10 \
              --config_path configs/cifar10 \
              --use_pretrained_model \
              --pretrained_type imagenet \
              --perturb_type classwise \
              --pretrained_version resnet18 \
              --perturb_tensor_filepath experiment/classwise/noise_generation/perturbation.pt