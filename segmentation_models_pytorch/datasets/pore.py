import os
import torch
import numpy as np

from torch.utils.data import Dataset
from PIL import Image
from tqdm import tqdm

class PoreDataset(Dataset):
    def __init__(self,path:str,transform=None):
        self.image_dir = os.path.join(path, "image")
        self.mask_dir = os.path.join(path, "mask")
        self.transform = transform
        self.image_filenames = sorted(os.listdir(self.image_dir))
        self.mask_filenames = sorted(os.listdir(self.mask_dir))
    
        # print(self.__getitem__()) 

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self,i):
        image_path = os.path.join(self.image_dir, self.image_filenames[i])
        mask_path = os.path.join(self.mask_dir, self.mask_filenames[i])
        
        image = Image.open(image_path)
        mask = Image.open(mask_path)

        image = np.array(image)
        mask = np.array(mask)

        if self.transform:
            augmented = self.transform(image, mask)
            image = augmented['image']            
            mask = augmented['mask']

        # 转换为tensor
        image = torch.from_numpy(image / 255.0).float().permute(2,0,1)      
        mask = torch.from_numpy(mask).long() 
        mask = mask.clamp(0, 1)          

        return image, mask
    
if __name__ == "__main__":
    poredataset = PoreDataset("/root/autodl-tmp/datasets/jiayilian")
    img, mask = poredataset[0]
    print(img, mask)