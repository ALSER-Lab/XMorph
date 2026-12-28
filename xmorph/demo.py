import numpy as np
from PIL import Image


def synthetic(level=0.14, seed=4):
    y, x = np.mgrid[-96:96, -96:96]
    theta = np.arctan2(y, x)
    mask = np.hypot(x, y) < 44 * (
        1 + level * np.cos(6 * theta) + 0.045 * np.cos(11 * theta)
    )
    img = np.clip(
        25
        + 105 * mask
        + 25 * np.cos(x / 12) * np.sin(y / 20)
        + np.random.default_rng(seed).normal(0, 9, x.shape),
        0,
        255,
    )
    return Image.fromarray(img.astype("uint8")), Image.fromarray(
        mask.astype("uint8") * 255
    )


def segment(image, checkpoint):
    import torch
    from torchvision import transforms
    from .train_v2 import create_model
    from PIL import Image

    net = create_model(False)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = weights.get("model_state_dict", weights)
    net.load_state_dict(
        {k: v for k, v in state.items() if not k.startswith("aux_classifier")}
    )
    net.eval()
    prep = transforms.Compose(
        [
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    with torch.inference_mode():
        m = net(prep(image.convert("RGB"))[None])["out"].argmax(1)[0].numpy()
    return Image.fromarray((255 * m).astype("uint8")).resize(
        image.size, Image.Resampling.NEAREST
    )
