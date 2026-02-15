import os
import torch
import numpy as np
import cv2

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
        mask = Image.open(mask_path).convert("L")

        image = np.array(image)
        mask = np.array(mask)

        if self.transform:
            augmented = self.transform(image, mask)
            image = augmented['image']            
            mask = augmented['mask']

        # 转换为tensor
        image = torch.from_numpy(image / 255.0).float()
        if len(image.shape) == 3:
            # print("input images is 8-bit/color RGB....")
            image = image.permute(2,0,1)      
        elif len(image.shape) == 2:
            # 灰度图像，扩展为3通道
            # print("input image is single-channel grayscale, expanding to 3 channels....")
            image = image.unsqueeze(0).repeat(3, 1, 1)
        mask = torch.from_numpy(mask).long() 
        mask = mask.clamp(0, 1)          

        return image, mask

class BaseDataset(Dataset):
    """进行图像读取，图像增强增强和图像预处理.
    Args:
        images_dir (str): 图像文件夹所在路径
        masks_dir (str): 图像分割的标签图像所在路径
        class_values (list): 用于图像分割的所有类别数
        augmentation (albumentations.Compose): 数据传输管道
        preprocessing (albumentations.Compose): 数据预处理
    """
    # CamVid数据集中用于图像分割的所有标签类别
    CLASSES = ['foreground']
    # CLASSES = ['sky', 'building', 'pole', 'road', 'pavement',
    #            'tree', 'signsymbol', 'fence', 'car',
    #            'pedestrian', 'bicyclist', 'unlabelled']

    def __init__(
            self,
            images_dir,
            masks_dir,
            classes=["foreground"],
            augmentation=None,
            preprocessing=None,
            size=(512,512),
    ):
        self.size = size
        self.ids = os.listdir(images_dir)
        self.images_fps = [os.path.join(images_dir, image_id) for image_id in self.ids]
        self.masks_fps = [os.path.join(masks_dir, image_id) for image_id in self.ids]

        # convert str names to class values on masks
        self.class_values = [self.CLASSES.index(cls.lower()) for cls in classes]

        self.augmentation = augmentation
        self.preprocessing = preprocessing

    def __getitem__(self, i):

        # read data
        image = cv2.imread(self.images_fps[i])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(self.masks_fps[i], 0)
        
        image = cv2.resize(image, dsize=self.size, interpolation=cv2.INTER_CUBIC)
        mask = cv2.resize(mask, dsize=self.size, interpolation=cv2.INTER_CUBIC)

        image = np.array(image)
        mask = np.array(mask)       

        # 从标签中提取特定的类别 (e.g. cars)
        mask = mask.astype(np.float32)
        masks = [mask / 255]
        mask = np.stack(masks, axis = -1)


        # 图像增强应用
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']

        image=np.resize(image,(self.size[0],self.size[1],3))
        mask = np.resize(mask, (self.size[0],self.size[1], 1))

        # 图像预处理应用
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample['image'], sample['mask']

        # 转换为tensor
        image = torch.from_numpy(image / 255.0).float()
        if len(image.shape) == 3:
            # print("input images is 8-bit/color RGB....")
            image = image.permute(2,0,1)      
        elif len(image.shape) == 2:
            # 灰度图像，扩展为3通道
            # print("input image is single-channel grayscale, expanding to 3 channels....")
            image = image.unsqueeze(0).repeat(3, 1, 1)
        mask = torch.from_numpy(mask).long() 
        mask = mask.permute(2,0,1)   
           
        return image, mask

    def __len__(self):
        return len(self.ids)
    
if __name__ == "__main__":
    poredataset = PoreDataset("/root/autodl-tmp/datasets/jiayilian")
    img, mask = poredataset[0]
    print(img, mask)