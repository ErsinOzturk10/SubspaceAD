# SubspaceAD
Notes:


*
how differentiate from normal
where is the anomalous



*
what I changed on my experiment



*
Datasets


*
model
facebook/dinov2-with-registers-base



*
preprocessing
336 × 336 pixel

patches from model is 14 × 14

336 / 14 = 24

24 × 24 = 576 patch location (feature vector)

Each patches has a feature vector that has 768 number



*
how many referans we have 

1-shot: 037.png

2-shot: 037.png + 204.png

4-shot: 037.png + 204.png + 100.png + 085.png



*
data augmentation

1 original + 10 rotated = 11

11 images × 576 = 6336 feature vector was sent to PCA 
That means, even if we use one image, PCA gets thousands patch features



*
PCA

on slides







