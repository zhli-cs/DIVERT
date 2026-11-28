import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
import math

if torch.cuda.is_available():
    device = torch.device('cuda')
else:
    device = torch.device('cpu')

class DIVERTPerturbation:
    def __init__(self, feature_mu_global, num_class, initial_targets, candidate_targets, topk_indices, epsilon=0.03137254901, num_steps=20, step_size=0.00784313725, feature_dim=512, embed_dim=512, device='cuda'):
        self.device = device
        self.epsilon = epsilon
        self.num_class = num_class
        self.num_steps = num_steps
        self.step_size = step_size
        self.feature_dim = feature_dim
        self.embed_dim = embed_dim # Attention embedding dimension
        self.feature_mu_global = feature_mu_global.to(device)

        # =========================================================================
        # Attention Mechanism Initialization
        # =========================================================================
        
        self.values = candidate_targets.detach().clone().to(device) 
        self.values[topk_indices] = initial_targets

        self.class_embeddings = nn.Parameter(torch.empty(num_class, embed_dim).to(device))
        self.key_proj = nn.Linear(feature_dim, embed_dim, bias=False).to(device)
        # Learnable inverse-temperature for attention sharpness (init=10 for sharp attention)
        self.attn_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)).to(device))

        with torch.no_grad():
            nn.init.orthogonal_(self.key_proj.weight)
            target_keys = self.key_proj(initial_targets)
            target_keys = F.normalize(target_keys, p=2, dim=1)
            self.class_embeddings.data.copy_(target_keys)

            print(f"Attack initialized with {num_class} externally selected targets.")

        self.optimizer_attn = torch.optim.Adam(
            [self.class_embeddings, self.attn_logit_scale] + list(self.key_proj.parameters()), 
            lr=0.01
        )

    def generate_targets(self):
        """
        Generate Targets using Cross-Attention.
        """
        Q = F.normalize(self.class_embeddings, p=2, dim=1)
        K = self.key_proj(self.values)
        K = F.normalize(K, p=2, dim=1)
        scale = self.attn_logit_scale.exp().clamp(max=100.0)
        attn_logits = torch.matmul(Q, K.T) * scale # [K, M]
        attn_weights = F.softmax(attn_logits, dim=1) # [K, M]
        raw_targets = torch.matmul(attn_weights, self.values) # [K, D]
        final_targets = F.normalize(raw_targets, p=2, dim=1)
        return final_targets

    def update_batch_noise(self, args, model, images, labels, criterion, class_noise, use_ce_loss=True):
        all_targets = self.generate_targets()
        all_targets = all_targets.detach()
        current_batch_targets = all_targets[labels]

        if class_noise is None:
            delta = torch.zeros_like(images).uniform_(-self.epsilon, self.epsilon).to(self.device)
        else:
            if isinstance(class_noise, np.ndarray):
                class_noise = torch.from_numpy(class_noise)
            class_noise = class_noise.to(self.device)
            # class_noise: [Num_Class, C, H, W] -> batch noise
            if class_noise.dim() == 4 and class_noise.shape[0] == self.num_class:
                delta = class_noise[labels].clone().detach()
            else:
                delta = class_noise.clone().detach()

        delta.requires_grad = True

        model.requires_grad_(False)
        for _ in range(self.num_steps):
            if delta.grad is not None:
                delta.grad.zero_()
            adv_images = torch.clamp(images + delta, 0, 1)
            features, logits = self.get_features_and_logits(model, adv_images, args)
            centered_feats = features - self.feature_mu_global.unsqueeze(0)
            loss_delta = 1 - F.cosine_similarity(centered_feats, current_batch_targets, dim=1).mean()

            if use_ce_loss:
                loss_CE = criterion(logits, labels)
                loss_final = loss_delta + loss_CE
            else:
                loss_CE = torch.tensor(0.0, device=self.device)
                loss_final = loss_delta
            loss_final.backward()

            # PGD Update
            with torch.no_grad():
                grad = delta.grad.detach()
                kernel_size = 5
                sigma = 1.0
                smoothed_grad = TF.gaussian_blur(grad, kernel_size=[kernel_size, kernel_size], sigma=[sigma, sigma])
                delta.data = delta.data - self.step_size * smoothed_grad.sign()
                delta.data = torch.clamp(delta.data, -self.epsilon, self.epsilon)
                delta.data = torch.clamp(images + delta.data, 0, 1) - images

            final_noise = delta.detach()
            final_perturb_images = torch.clamp(images + final_noise, 0, 1).detach()

        return final_perturb_images, final_noise, loss_delta, loss_CE

    def update_attention(self, args, model, adv_images, labels):
        adv_images = torch.clamp(adv_images, 0, 1).detach()
        features, logits = self.get_features_and_logits(model, adv_images, args)
        
        # Center features
        centered_feats = (features - self.feature_mu_global.unsqueeze(0)).detach() # Detach features side
        all_targets = self.generate_targets()
        current_batch_targets = all_targets[labels] # [B, D]
        loss_target = 1 - F.cosine_similarity(centered_feats, current_batch_targets, dim=1).mean()
        
        # diversity loss
        gram_matrix = torch.matmul(all_targets, all_targets.T)
        identity = torch.eye(self.num_class, device=self.device)
        loss_diverse = torch.norm(gram_matrix - identity, p='fro')
        
        # final Loss
        total_loss = loss_target + args.lambda_div * loss_diverse
        
        self.optimizer_attn.zero_grad()
        total_loss.backward()
        self.optimizer_attn.step()
        
        return loss_target, loss_diverse

    def get_features_and_logits(self, model, images, args):
        model.eval()
        features_list = []

        def hook_fn(module, input, output):
            features_list.append(input[0].flatten(1))

        last_layer = _get_last_layer(model)  
        handle = last_layer.register_forward_hook(hook_fn)

        try:
            logits = model(images)
        finally:
            handle.remove()

        if len(features_list) > 0:
            features = features_list[0]
        elif isinstance(logits, tuple):
            features = logits[1]
            logits = logits[0]
        else:
            raise ValueError(
                f"Hook on {type(last_layer).__name__} ({last_layer}) did not fire during forward of "
                f"{type(model).__name__}. The resolved 'last layer' is not actually called in the forward pass."
            )

        return features, logits

def _get_last_layer(model):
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