   precision    recall  f1-score   support

        fake       0.94      0.96      0.95       980
        real       0.96      0.94      0.95      1020

    accuracy                           0.95      2000
   macro avg       0.95      0.95      0.95      2000
weighted avg       0.95      0.95      0.95      2000

[[944  36]
 [ 64 956]]

 INCONCLUSIVE CUTOFF :
 cutoff 0.5: keeps 100% of photos, accuracy on those = 0.949
cutoff 0.6: keeps 98% of photos, accuracy on those = 0.958
cutoff 0.7: keeps 96% of photos, accuracy on those = 0.967
cutoff 0.8: keeps 94% of photos, accuracy on those = 0.973
cutoff 0.9: keeps 89% of photos, accuracy on those = 0.981

Chosen cutoff: 0.80. Photos with top confidence below 0.80 are shown as "Inconclusive".
At this cutoff the model answers 94% of photos with 97.3% accuracy (measured on the validation set).

Limitation : 
1.Works on StyleGAN-style faces (95% test accuracy); fails on faces from newer generators, tested with one example.” For a demo, use StyleGAN-type fakes and say plainly what the model covers. This is honest and takes no extra time.
2.The 95% is only for the same kind of images. It was measured on the same dataset the model trained on. Real-world photos from Google, social media or phones may score much lower.
3.Small training subset. It used 10,000 images (a small fraction of the dataset) and 3 epochs. This was enough to learn the dataset well, but more variety would help more than more of the same.
4.The heatmap is not proof. Grad-CAM shows where the model looked, not why an image is fake, and it can highlight irrelevant areas.
5.No face check. A landscape or logo would still get a confident answer, so the backend needs a no-face check.


http://127.0.0.1:5000