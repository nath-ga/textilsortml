# src/augmentation.py
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
DEFAULT_IMG_SIZE = 512

def _base(size=DEFAULT_IMG_SIZE):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

def _rotate_block(size, degrees):
    # etwas größer skalieren, drehen mit weißem Fill, dann zurück auf 512 croppen
    pad = 16  # klein halten, damit es schnell bleibt
    return [
        transforms.Resize((size + pad, size + pad)),
        transforms.RandomRotation(
            degrees=degrees,
            interpolation=InterpolationMode.BILINEAR,
            expand=True,
            fill=(255, 255, 255)   # WICHTIG: weißer Hintergrund statt schwarz
        ),
        transforms.CenterCrop(size),
    ]

def _light(size=DEFAULT_IMG_SIZE):
    return transforms.Compose(
        [transforms.Resize((size, size)),
         transforms.RandomHorizontalFlip(p=0.5),
        * _rotate_block(size, degrees=8),
         transforms.ToTensor(),
         transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )

def _medium(size=DEFAULT_IMG_SIZE):
    return transforms.Compose(
        [transforms.Resize((size, size)),
         transforms.RandomHorizontalFlip(p=0.5),
        * _rotate_block(size, degrees=12),
         transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
         transforms.ToTensor(),
         transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )

def _strong(size=DEFAULT_IMG_SIZE):
    return transforms.Compose(
        [transforms.Resize((size, size)),
         transforms.RandomHorizontalFlip(p=0.5),
        * _rotate_block(size, degrees=20),
         transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.04),
         transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
         # RandomErasing erstmal weglassen – bei Mini-Datasets oft kontraproduktiv
         transforms.ToTensor(),
         transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    )

def get_transforms(augmentation_level: str, phase: str, size: int = DEFAULT_IMG_SIZE):
    if phase == "test":
        return _base(size)
    level = (augmentation_level or "none").lower()
    if level == "light":  return _light(size)
    if level == "medium": return _medium(size)
    if level == "strong": return _strong(size)
    return _base(size)

