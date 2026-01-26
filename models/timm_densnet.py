import timm
import torch
import torch.hub
from timm.models import checkpoint_seq
from utils.helper import InspectionLayer
from utils.lrp_canonizers import ResNetCanonizer

def get_densenet_timm(name, ckpt_path=None, pretrained=False, n_class: int = None) -> torch.nn.Module:
    name = 'densenet121.tv_in1k'
    model = timm.create_model('densenet121.tv_in1k', pretrained, num_classes=n_class) #global_pool=None 11221
    # print(timm.data.resolve_model_data_config(model))
    #model = m(weights=weights)

    if n_class and n_class != 1000:
        num_in = model.fc.in_features
        model.fc = torch.nn.Linear(num_in, n_class, bias=True)
    if ckpt_path:
        checkpoint = torch.load(ckpt_path)
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        if "module" in list(checkpoint.keys())[0]:
            checkpoint = {k.replace("module.", ""): v for k, v in checkpoint.items()}
        model.load_state_dict(checkpoint)

    model.block_0 = InspectionLayer()
    model.block_1 = InspectionLayer()
    model.block_2 = InspectionLayer()
    model.block_3 = InspectionLayer()

    model.forward_features = forward_features_.__get__(model)
    return model

def forward_features(self, x):
    x = self.features.conv0(x)
    x = self.features.norm0(x)
    x = self.features.relu0(x)
    x = self.features.pool0(x)

    x = self.features.denseblock1(x)
    x = self.features.transition1(x)
    x = self.block_0(x)
    x = self.features.denseblock2(x)
    x = self.features.transition2(x)
    x = self.block_1(x)
    x = self.features.denseblock3(x)
    x = self.features.transition3(x)
    x = self.block_2(x)
    x = self.features.denseblock4(x)
    x = self.features.norm5(x)
    x = self.block_3(x)
    return x

def forward_(self, x: torch.Tensor) -> torch.Tensor:
    x = self.global_pool(x)
    x = torch.flatten(x, 1)
    x = self.classifier(x)
    return x


def get_resnet_canonizer():
    return ResNetCanonizer()

