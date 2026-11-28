python perturbation.py --config_path configs/cifar10 \
                       --train_data_type CIFAR10 \
                       --test_data_type CIFAR10  \
                       --noise_shape 10 3 224 224 \
                       --epoch 60 \
                       --perturb_type classwise \
                       --pretrained_version resnet18