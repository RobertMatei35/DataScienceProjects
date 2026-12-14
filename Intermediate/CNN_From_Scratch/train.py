from model import ImageCNN
from utils import set_seed, get_device, count_parameters, save_json

set_seed(42)
device = get_device()
model = ImageCNN(in_channels=3, num_classes=10, image_size=32).to(device)
print("NN number of parameters: ", count_parameters(model))
save_json({'test': 1}, "Intermediate/CNN_From_Scratch/outputs/test/check.json")