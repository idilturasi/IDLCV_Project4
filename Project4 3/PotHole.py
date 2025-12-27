import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision.transforms as transforms
from tqdm import tqdm

from PotHoleLib.PotHoleData import *
#from PotHoleLib.PotholeROI import *

if __name__ == "__main__":
    
    
    ### Load Data ###
    train_split = 0.8
    batch_size = 4
    transform = transforms.Compose([transforms.ToTensor()])

    ph_data = PotHoleProposalsDataset(transforms.Resize((224,224)))

    generator = torch.Generator().manual_seed(22) # For reproducability
    ph_train, ph_test, ph_val = random_split(ph_data,
                                       [train_split,(1-train_split)/2,(1-train_split)/2],
                                       generator=generator)

    ph_loader_train = DataLoader(ph_train, batch_size=batch_size, shuffle=True)
    ph_loader_test = DataLoader(ph_test, batch_size=batch_size, shuffle=False)
    ph_loader_val = DataLoader(ph_val, batch_size=batch_size, shuffle=False)
    
    ### Configure Device ###
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("Device:", device)

    ph_data[0]

    

    

    