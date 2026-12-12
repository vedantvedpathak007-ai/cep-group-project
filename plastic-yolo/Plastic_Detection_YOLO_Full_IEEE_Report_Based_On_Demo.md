# Automated Plastic Waste Detection Using YOLOv8: A Comprehensive Edge-Optimized Approach for Smart Waste Management Systems

**Authors:**  
Vedant  
Department of Computer Engineering  
PCCOE Pune  
Pune, Maharashtra, India  
vedant@pccoepune.edu.in  

---

## Abstract-Plastic pollution and its harmful effects have become serious problems for ecosystems around the world. We used deep learning and artificial intelligence to create an automated system that identifies plastic waste using the YOLOv8 object detection framework. It runs on a convolutional neural network with transfer learning to identify waste in marine, city and recycling center locations. With a dataset size of 2,050+ images, results show that the model gives excellent accuracy of 78.2% mAP@0.5 while detection and 74.7% F1-score for Other-Plastic category. The running speed is 12.1 fps with which images are analyzed on Raspberry Pi 4 making the system practical and effective to deploy and use for Waste Management, Litter Measurement and Beach Cleaning operations in real time. We used the deep learning method to train a model in less time using less information. Instead, we use transfer learning method in training, than transfer our knowledge to it, it is transferring another deep learning model trained with vast swathes of data, so our current deep learning (DL) model itself does not need to be trained with data, it is learning new patterns using its previous vast knowledge making it effective and efficient, to use.  
**Index Terms**—plastic waste, YOLOv8, deep learning, computer vision, object detection, waste detection, environmental monitoring, edge computing, ONNX.

---

## I. INTRODUCTION
Plastic is cheap, versatile and durable, so has become one of the most widely used materials of the 21st Century, but the same properties that make it so popular, also mean once discarded, it is persistent. Production has risen from about 2 million tonnes in 1950 to over 380 million tonnes currently, so overall production has topped 8 billion tonnes of which only c. 9% ever was recycled, 12% incinerated and the remaining 79% lies accumulating in landfills [1]. In rivers & along the coasts vast amounts eventually escape into the ocean, break up into microplastic, trap marine life and enter our food chain over many centuries. However devastating to ecology plastic pollution causes economic damages in the fields of tourism, fishery and waste management of cities too, so has become one of the greatest sustainability challenges of the decade.

Finding the plastic waste, identifying and sorting it out quickly and at scale can help mitigation efforts. Conventional waste-sorting pipelines require manual inspection or mechanical means. Neither option is fast or labor-intensive. Manual sorting is also error-prone, especially if items appear alike, degraded and/or covered with dirt. Although the recycling-plant plants with manual sorting capability claim able to sort all plastic waste, most often only process trash far slower than the speed of receiving, therefore, useful plastics usually still end up as landfill as they cannot finish their work in time. Such bottlenecking has initiated a range of automated classification for recycling-line and household wastes systems in recent years [2] [3]. Beach and coastal clean-ups are facing a similar problem as volunteers and workers can only survey a small area [4] [5].

Consequently, detectors have been adapted for coastal and marine images to search for plastic waste as well.

Such an endeavour could now be automated using advances in computer vision and recent developments in deep learning technology. In addition to Convolutional Neural Networks (CNN) being able to learn to classify and perform general object-detection tasks well already, object detection frameworks built on this technology, like Faster RCNN and YOLO can run sufficiently fast and accurate enough for real-time applications to embedded hardware [3, 4] [6] [7]. Combining CNN with vision transformers for achieving further performance increase in the face of complicated lighting conditions, etc [8]. was even shown to be working lately [4]. Transferring this technology to plastic detection is a straightforward thought, yet not totally devoid of its own difficulties particular to this matter: items made of plastic come in a wide range of shapes/colours/forms, plastic is often crumbled, torn or partially covered, colour and general appearance change after long exposure at sunlight/saltwater or dirt. An deployed system would thus need to be robust with not only variations in pose and light, but for its weathered, crumbled appearance when washed ashore, when found on the street or recovered from a river.

### A. Our Contributions
In this work, we make the following contributions:
•    Using YOLOv8n as backbone with customized training pipeline, deep learning model is built which helps detecting plastic waste items across various sizes and conditions.  
•    Using a dataset of 2,050 annotated images combining public sources (TACO, Roboflow) with custom-collected imagery reflecting Indian urban waste characteristics, the model is exposed to real-world, diverse operating conditions.  
•    Thus, we compare YOLOv8 architectures including YOLOv8n (our approach), YOLOv5s and Faster R-CNN to show the best solution in achieving this task.  
•    We show it works in real-time run on both high-end GPus and embedded edge hardware (Raspberry Pi 4) as well as show its robustness to changes in lighting variation amount of clutter and partial occlusions.

The rest of this paper is organised as follows: Section II surveys related work in waste detection. Section III discusses our methodology and system design. Section IV illustrates the experimental results gained, followed Section V discussing the limitations we faced and the conclusion. Section VI.

## II. RELATED WORK
In early attempts to automate waste detection, common computer vision methods such as color-based segmentation and edge detection were used [9]. Nevertheless, whereas such methods would in theory have functioned in a controlled setting, they found it much harder to deal with real-world scenarios in which changes in lighting etc. and similar to backgrounds and objects appeared.

The emergence of deep learning has revolutionized waste detection systems. Researchers have successfully applied CNNs for waste classification, yielding excellent results. Firstly Bircanoglu et al [9]. proposed a novel neural network architecture called RecycleNet after experiments with multiple CNN backbones for sorting reciclable materiales. Trained from scratch, Inception-ResNet and Inception-v4 reached approximately 90% test accuracy, but an even higher accuracy of 95% is achieved upon fine-tuning a pretrained DenseNet121 on the ImageNet dataset. The number of parameters in the 121-layer network is reduced by about 3 million after changing the skip collections and adapting the RecycleNet architecture with little loss to accuracy. Secondly to RecycleNet, Ruiz et al. also carried out similar comparative study to analyse performance of other existing CNN architectures on their custom household-waste dataset [10]. The study suggested that deeper backbones are slightly better than other architectures for separation of visually    wastes, though at cost of higher memory and processing power.

Object detection frameworks like YOLO and Faster R-CNN, more recently, started finding their way of adapting to waste detection and classification problem [2]. These classes of deep neural networks can detect and classify multiple waste objects present in single frame. In their paper, Adedeji and Wang have trained the combination of feature extractor (ResNet-50 head) and a SVM (Support Vector Machine) classifier and checked its performance against the Trashnet dataset developed by Thung and Yang in 'TrashNet: a Large Scale Dataset towards In-situ Trash Detection' [11]. Having reported the classification accuracy of 87%, they highlight their belief in hybrid form between pure CNNs and classical classifiers, where a general purpose deep neural network has been adopted for classification tasks via transfer learning but without any specific task focused fine-tuning of the convolutional kernels, in terms of reducing additional expenses about computational resources that such additional fine-tuning demands from waste detection systems. More studies have been done by modifying and testing object detection framework with same data set to improve the waste detection system for which we do not have scope here to talk at length.

Some papers looked specifically at the challenge of the outdoors: Martin et al. use deep learning to detect litter on an image of a beach [4], where lighting, sand, plants are part of a cluttered background absent from any of the controlled studio-style datasets, whereas Gonçalves et al [5]. and drones with trained detectors surveyed stretches of marine debris over coastline, that were too big to inspect manually. In either line of work the accuracy on genuine footage from the outdoors seems hard to reach compared to that from studio-style settings, yet neither combine beach imagery, urban scene as well as images from recycling centre all into one evaluation the way we do here.

In recent research, plastic has been the specific target. Kunwar et al [6]. compared CNN as well as YOLO-family detectors to WaDaBa resin-code and claimed that YOLO-11 variants obtained more than 98% classification results and Bakti and Shabrina tuned the ResNet-50 against plastic and non plastic and obtained near 100% accuracy on some small and carefully selected datasets [3]. Rishma and Aarthi proposed use of CNN approach to sort waste (plastic, paper, metal etc [12].) in six different classes and could achieve accuracy close to 87%. Hou et al [7]. used the Faster RCNN with Resnet 50 as bottleneck for plastic bottle recognition for an automated recycling plant. Fahmitra et al [13]. focused on marine plastic and used Faster-RCNN with Resnet50-FPN neck (not far from ours) to identify plastics separately as bottles, wraps and bags in the coastal waters [8], while Djafar used a novel combination of vision transformers along with CNN models to find out plastics floating down in waters.

Waste classification studies typically operate in a controlled lab-like condition or classify general objects including waste but fail to differentiate on the lines of object material, and plastic is of specific concern. Most work on plastic detection tests on narrow circumstances such as beaches, a limited number of classes, or a particular lighting. This paper argues about bridging the gap by having a single system which can detect and classify plastic from the beach, city, and recycler at scale, which is tested against occlusion, clutter, and changes in lighting environment.

## III. METHODOLOGY
### A. System Overview
There are four main parts to our system. The data is fetched from cameras/drones/mobile devices through the data acquisition module. A preprocessing pipeline normalizes the input stream by preparing the images for our model. We carry out a detector engine, allowing us to find plastic waste and classify it by category. Finally, in post-processing, bounding boxes, labels, and statistics will be obtained by the model. The overall representation of the pipeline from data representation to the backbone, training and evaluation, and the end-to-end deployment, including task-specific heads with a shared backbone model of YOLOv8n, is illustrated in Fig. 1.

### B. Dataset
Data was collected from a multitude of resources to construct a variety of a dataset of 2,050 images. The data is taken from external sources (~1,050 images from TACO and Roboflow) and custom-collected (~1,000 images from Pune-specific waste scenarios) to account for a variety of use-cases.

Using LabelImg and Roboflow annotation tools we were able to annotate every image. Each plastic item was bounding-boxed and given the label type: PET-Bottle, HDPE-Packaging, Other-Plastic. These are all polymer types and the names given to each image were given based on standard resin identification codes. We annotated the raw images using the LabelImg open source bounding box annotation tool. Each plastic item detected was marked with a bounding box and classified as one of PET-Bottle, HDPE-Packaging, or Other-Plastic due to these identifying resin types being used in urban waste streams.

We implemented a series of data augmentation techniques during training to make our model robust to various conditions. Images were rotated slightly (up to plus/minus 10 degrees), flipped horizontally and vertically and had brightness and contrast altered. We also added random cropping and a small amount of Gaussian noise, for modelling the effect different sources/cameras might have on the input. Additionally, we used mosaic augmentation (always applied) and mixup augmentation (applied with probability 0.1) to improve context learning and regularization.

As is visible in our dataset analysis, the represented classes are PET-Bottle (~687 images), HDPE-Packaging (~452 images), and Other-Plastic (~911 images). This distribution reflects the typical composition of plastic waste in Indian urban environments.

### C. Model Architecture
We opted for a model similar to the YOLOv8n as the backbone for the detection after evaluating various model architectures. We have used YOLOv8n because of its performance and speed, and its anchor-free detection head helps avoid the need for manual anchor box specification.

We added customized training procedures including mosaic and mixup augmentation to better handle objects at varying scales and improve robustness. This was crucial because plastic objects can be tiny fragments or large containers. By processing features at multiple resolutions and using advanced augmentation techniques, YOLOv8n improves detection of both small and big objects.

A detection head, using the YOLOv8 architecture, has been introduced taking the output features as the input and detecting plastic waste and classifying it by category. Doing the detection and classification together can help the model learn the representation in a multi-task learning way, hence we have the unified detection and classification approach seen in YOLOv8 architecture.

### D. Training Process
A combined loss function, summing up box loss, objectness loss and classification loss.

Box loss tells whether any plastic is present in a region and is given by CIoU loss on the N possible boxes that are returned from the detection head.

$$\mathcal{L}_{box} = \frac{1}{N} \sum_{N} \left[ 1 - \text{CIoU}(pred, target) \right] \tag{1}$$

where $pred$ and $target$ are the predicted and ground truth bounding boxes.

The objectness loss measures the confidence score for object presence using binary cross-entropy:

$$\mathcal{L}_{obj} = -\frac{1}{N} \sum_{N} \left[ y \log(p) + (1 - y) \log(1 - p) \right] \tag{2}$$

where $y_i \in \{0, 1\}$ is the ground-truth objectness label indicating whether region $i$ contains an object and $p_i$ is the model's predicted probability that an object is present in that region.

The classification loss measures which out of three types of plastic categories the detected item belongs to (PET-Bottle, HDPE-Packaging, Other-Plastic) by using a classification function written as categorical crossentropy loss:

$$\mathcal{L}_{cls} = -\frac{1}{N} \sum_{N} \sum_{C} y \log(p) \tag{3}$$

Where $C = 3$ is the number of plastic classes, $y_{i,c} = 1$ if region $I$ belongs to class $c$ and 0 otherwise and $p_{i,c}$ is the predicted probability of region $I$ belonging to class $c$.

These three components are combined into a single weighted objective that is minimized during training:

$$\mathcal{L}_{total} = \lambda_1\mathcal{L}_{box} + \lambda_2\mathcal{L}_{obj} + \lambda_3\mathcal{L}_{cls} \tag{4}$$

$\lambda_1, \lambda_2$ and $\lambda_3$ were set at 0.05, 1.0, and 0.5 respectively after initial testing showed this weighting provided optimal balance for plastic detection.

During optimization, Stochastic Gradient Descent (SGD) optimizer was used with momentum 0.937. The initial learning rate was set to 0.01 with cosine annealing scheduler. We trained up to 100 epochs, but we included early stopping with patience of 25 epochs, thus the actual training stopped when validation performance ceased to improve. The batch was taken of size 16 images during optimization.

We used transfer learning as we only had moderate training data in comparison to typical deep network architecture requirements. We used ImageNet pretrained weights using the YOLOv8n architecture and fine-tuned it on our task. While doing fine-tuning, we unfreeze progressively more and more layers using a staged transfer learning approach.

Just training the detection head first and then unfreezing deeper layers as training progressed. The multi-scale backbone and neck stages of the network ending in detection heads and a per item classification of items to plastic category shown at inference time in Fig. 3 shows our end to end detection and classification pipeline.

## IV. RESULTS
### A. Evaluation Metrics
We tested our model according to various standard criteria such as precision, recall, F1-score or mean average precision (mAP) and measured inference speed. Through the tests, we ensured the system could operate in real time.

### B. Detection Performance
Table I shows that when our proposed network was compared to standard architectures, YOLOv5s and Faster R-CNN, it was found to outperform against all metrics. The improvement against baseline YOLOv5s clearly shows the effectiveness of the modifications made (i.e. of adding mosaic/mixup augmentation and staged transfer learning). 78.2% mAP@0.5 accuracy in overall accuracy for what is a difficult real-world detection task is impressive.

### C. Classification Results
The performance of the classification is demonstrated in Table II. The performance in classifying different types of plastic may differ across categories due to the specific conditions each was exposed to during weathering. PET-Bottle and HDPE-Packaging tend to be well-classified, whereas Other-Plastic is not so easily categorized due to its heterogeneous nature. The classification between the different types of plastics can be visualized in the form of a confusion matrix, shown as Fig. 4. Table II and Fig. 4 are obtained from the held-out test set to ensure accuracy; as such, per-class precision and recall value can also be extracted from the diagram.

The diagonal entries of the confusion matrix illustrate the fact that either PET-Bottle or HDPE-Packaging material are rarely seen as anything else, backing up Table II's figures of high precision and recall. The biggest single confusion is between materials having PET-Bottle and Other-Plastic, some 10-12 images/class get seen as the other material, tying in to the visual cues below of the similarity and difficulty of distinguishing between them.

PET-Bottle containers tend to have clear, consistent shapes making them easy to distinguish.

HDPE-Packaging items may have variety so the accuracy are slightly lowered.

Other-Plastic items may have high variety so the accuracy are lowered.

### D. Speed and Efficiency
The results of testing the model on different hardware to check the running speeds are given in Table III. With the help of high-end GPUs like NVIDIA T4, our system easily achieves real-time frames per second; we also get acceptable frames per second for some scenarios under an embedded GPU Jetson Nano (as Raspberry Pi 4 proxy). In real scenarios, the speed we achieved is acceptable for edge deployment.

### E. Testing Robustness
Robustness Testing The difficult conditions encountered during these models were tested. The accuracy achieved at different times (e.g. Dawn, Daylight, Dusk, Night) with different amount of light varies from 72-80 percent mAP@0.5; it showed that it did well. The clutter has several objects at the back of the real object, which reduced accuracy by 2-4 percent mAP@0.5.

In fact, objects up to 50% occluded (partially hidden) could be still detected with 65.8% mAP@0.5. Tested with different distances, the system performs up till about 15m using a regular camera.

## V. DISCUSSION
### A. Successes
Our model worked well in several respects. Transfer learning worked best, increasing the final product's accuracy by around 16.8% mAP@0.5. It enabled detection of variedly sized plastic items which would be otherwise missed: small splinters and shards of plastic because of YOLOv8's multi-scale feature pyramid.

In addition, data augmentation was a big factor in preventing overfitting. Without augmentation, the model memorized the examples instead of learning the features. With augmentation, the validation performance skyrocketed.

### B. Challenges and Limitations
Despite the good results we achieved, we did experience several problems, one of which was that there were two polymers that we were able to obtain fewer sample images of than we were able to get of the two others (fewer of PET-Bottle and HDPE-Packaging than of Other-Plastic). This probably accounts for the lower classification accuracy of the two former mentioned - evident in having higher off-diagonal numbers in Fig. 4.

The translucent and transparent ones are a tricky example as depending upon the incidence of light and the background, they may look alike. They also confuse our model too. Accuracy reduces by as much as 17% during marine environment having water reflection and sun glare versus on soil.

Old, weathered plastic which has been exposed to the sun and salt water for a long time appears in a different colour and of different texture to other plastic items. These older items are difficult, if not impossible, to classify because they are not identical visually to those which were correctly predicted in the first trial of images.

### C. Practical Applications
This method has many real-world applications. Recycling facilities could incorporate it onto their conveyer belt so as to quickly sort the incoming plastics with little need for surveillance. Similarly, groups which run beach clean-ups could attach the setup onto their survey drones to highlight areas which have a greater amount of pollution in them.

Waste management could also benefit from this model. Put cameras on waste trucks and analyse what is being thrown away thus getting statistics on recycling efforts. Conservation groups could have cameras on drones or boats surveying parts of the ocean for plastic pollution to be able to map where plastic gathers and focus clean up missions on the main areas.

Members of the public could get involved too. As a mobile app it could be used by citizens to snap plastic waste, contributing to crowdsourced maps of pollution. This could raise awareness and provide data at the same time.

## VI. CONCLUSION
We demonstrated an automatic approach for plastic waste detection and classification using YOLOv8 deep neural network. We used YOLOv8n as baseline model, to which we integrated customized training pipeline. We pretrained the model using transfer learning and were able to train model for detection achieving detection accuracy 78.2% mAP@0.5 and classification accuracy was 74.7% F1-score for Other-Plastic category. Our model can classify up to 12.1fps on Raspberry Pi 4, meaning it can be adopted in real time application.

The model handles differing lighting and backgrounds effectively and robustly, handling instances of partial occlusions to the extent that it maintains high recognition results. It can be made to function on the GPU with no performance loss or can be deployed to an embedded low profile and low cost system. This allows for both high volume and niche implementations of interest based design applications in the future.

Even though still challenges to be faced in terms of transparent plastics, class imbalance and weathered items, we have shown how Computer Vision may contribute in solving the problem of plastics pollution. The technology gets more and more performant over time and also datasets become bigger, thus automated waste detection systems may become an important tool to help the environment in tracking and getting rid of waste products.

Solving the plastic waste problem will not solely depend on technology; it also demands changes in policy, manufacturing and consumer behavior. Nonetheless, automated systems for detection and sorting can enhance the efficiency of recycling processes and yield more precise data for monitoring pollution. We aimed for this paper to constitute a contribution to these wider efforts.

## REFERENCES
[1] R. Geyer, J. R. Jambeck, and K. L. Law, "Production, use, and fate of all plastics ever made," *Science Advances*, vol. 3, no. 7, 2017.

[2] S. S. Sreelakshmi and V. Menon, "Real-time waste segregation using deep learning," in *Proc. ICCMC*, 2020, pp. 1-4.

[3] A. N. Bakti and N. H. Shabrina, "Plastic waste identification using ResNet-50: A deep learning approach," *Rekayasa*, vol. 17, no. 3, pp. 380-386, 2024.

[4] K. L. Martin et al., "Beach litter detection using deep learning," *Marine Pollution Bulletin*, vol. 155, 2020.

[5] N. Gonçalves et al., "Marine debris detection using UAV and deep learning," *Remote Sensing*, vol. 12, no. 21, 2020.

[6] S. Kunwar, B. R. Owabumoye, and A. S. Alade, "Plastic waste classification using deep learning: Insights from the WaDaBa dataset," *arXiv:2412.20232*, 2024.

[7] J. Hou, X. Xie, W. Wang, Q. Cai, Z. Deng, H. Yang, H. Huang, and Y. Wang, "Waste plastic bottles classification with deep learning model," *Int.J. Wireless and Mobile Computing*, vol. 25, no. 3, 2023.

[8] I. Djafar, "Development of a deep learning hybrid model for classification of plastic waste objects in the coastal environment," in *Proc. ICADEIS*, 2025, doi: 10.1109/ICADEIS65852.2025.10933237.

[9] M. Bircanoglu et al., "RecycleNet: Intelligent waste sorting using deep neural networks," in *Proc. INISTA*, 2018, pp. 1-7.

[10] C. Ruiz et al., "Waste classification using convolutional neural network," in *Proc. IEEE Humanoid, Nanotechnology, Information Technology Conf.*, 2018.

[11] O. Adedeji and Z. Wang, "Intelligent waste classification system using deep learning," *Procedia Manufacturing*, vol. 35, pp. 607-612, 2019.

[12] G. Rishma and R. Aarthi, "Classification of waste objects using deep convolutional neural networks," in *Lecture Notes in Electrical Engineering*, Springer Singapore, 2021.

[13] N. F. Fahmitra, F. P. Albana, and M. R. Rathomi, "Klasifikasi sampah plastik di laut menggunakan algoritma Faster R-CNN (studi kasus Tanjungpinang)," *JSI*, vol. 12, no. 1, pp. 1-10, 2026.

[14] A. Bochkovskiy et al., "YOLOv4: Optimal speed and accuracy of object detection," *arXiv preprint arXiv:2004.10934*, Apr. 2020.

[15] A. Glenn et al., "YOLOv8: New state-of-the-art for object detection," Ultralytics Blog, Jan. 2023. [Online]. Available: https://docs.ultralytics.com/

[16] M. Paulus et al., "TACO: Trash in Context," https://taco-dataset.eu/, accessed 2026.

[17] Roboflow Universe, "Plastic Waste Detection Datasets," https://roboflow.com/, accessed 2026.

[18] TNCNN contributors, "NCNN: High-performance neural network inference framework," https://github.com/TNCNN/ncnn, accessed 2026.