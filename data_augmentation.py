import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import albumentations as A


train_dir = 'datasets/images/train'  
label_dir = 'datasets/labels/train'  
output_dir = 'datasets/images/train_augment'  


if not os.path.exists(output_dir):
    os.makedirs(output_dir)


transform = A.Compose([
    A.HorizontalFlip(p=0.5),  
    A.VerticalFlip(p=0.5),  
    A.Rotate(limit=25, p=0.5),  
    A.GaussNoise(var_limit=(0, 25), p=0.5),  
    A.RandomBrightnessContrast(p=0.5),  
])


for filename in os.listdir(train_dir):
    if filename.endswith('.jpg') or filename.endswith('.png'):
       
        img_path = os.path.join(train_dir, filename)
        image = cv2.imread(img_path)

        
        label_filename = os.path.splitext(filename)[0] + '.txt'
        label_path = os.path.join(label_dir, label_filename)

        with open(label_path, 'r') as file:
            labels = file.readlines()

        
        for i in range(5):  
            augmented_image = transform(image=image)['image']

            
            augmented_filename = f"{os.path.splitext(filename)[0]}_aug_{i + 1}.jpg"
            cv2.imwrite(os.path.join(output_dir, augmented_filename), augmented_image)

            
            augmented_label_filename = f"{os.path.splitext(label_filename)[0]}_aug_{i + 1}.txt"
            augmented_label_path = os.path.join(output_dir, augmented_label_filename)

            
            with open(augmented_label_path, 'w') as augmented_file:
                
                augmented_file.writelines(labels)

print("Data augmentation process completed!")
