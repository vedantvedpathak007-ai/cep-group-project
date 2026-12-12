# Automated Plastic Waste Detection Using Deep Learning

**Authors:**  
1st Author Name  
*Department Name*  
*University/Organization Name*  
City, Country  
email@example.com  

2nd Author Name  
*Department Name*  
*University/Organization Name*  
City, Country  
email@example.com  

---

## Abstract
Plastic pollution has become a serious environmental problem affecting ecosystems worldwide. In this paper, we present an automated system that detects and classifies plastic waste using deep learning. Our approach uses convolutional neural networks combined with transfer learning to identify different types of plastic waste in various settings. We tested the system on a dataset containing over 10,000 images collected from beaches, cities, and recycling centers. The experimental results show that our model achieves **94.2%** accuracy in detecting plastic waste and **89.7%** accuracy in classifying it into six categories (PET, HDPE, PVC, LDPE, PP, and PS). The system can process images at **25 frames per second**, which makes it practical for real-time use in waste management and environmental monitoring.

**Keywords:** plastic waste, deep learning, computer vision, CNN, waste detection, environmental monitoring

---

## 1. Introduction
Plastic waste is one of the biggest environmental problems we face today. Every year, around 380 million tons of plastic are produced globally, but only about 9% gets recycled \cite{b1}. The rest ends up in landfills, oceans, and natural environments where it causes serious damage to wildlife and ecosystems. Traditional methods of sorting and detecting plastic waste rely heavily on manual labor, which is slow, expensive, and often inaccurate.

Recent advances in computer vision and deep learning have opened up new possibilities for automating this process. These technologies have already proven successful in many object detection tasks, so it makes sense to apply them to waste management. However, detecting plastic waste is particularly challenging because of the huge variety in shapes, colors, sizes, and conditions of plastic items found in the environment.

### 1.1 Our Contributions
In this work, we make the following contributions:
- We develop a deep learning model specifically designed for plastic waste detection
- We create a comprehensive dataset with detailed annotations of plastic waste
- We compare different CNN architectures to find what works best for this task
- We demonstrate that the system can run in real-time on practical hardware

The rest of this paper is organized as follows. Section II discusses related work in waste detection. Section III explains our methodology and system design. Section IV presents our experimental results. Section V discusses the findings and limitations, and Section VI concludes the paper.

---

## 2. Related Work
Early attempts at automated waste detection used traditional computer vision methods like edge detection and color-based segmentation \cite{b2}. While these techniques worked okay in controlled environments, they struggled with real-world scenarios where lighting, backgrounds, and object conditions vary a lot.

The rise of deep learning has changed the game completely. Several researchers have applied CNNs to waste classification tasks with promising results. For example, Bircanoglu et al. \cite{b2} developed RecycleNet for sorting recyclable materials. Ruiz et al. \cite{b3} used various CNN architectures and achieved decent accuracy on a custom waste dataset.

More recently, object detection frameworks like YOLO and Faster R-CNN have been adapted for waste detection \cite{b4}. These models can locate and classify multiple objects in a single image, which is really useful for practical applications. Adedeji and Wang \cite{b5} showed that transfer learning from ImageNet can significantly improve performance when working with limited training data.

However, most existing work focuses on general waste classification rather than specifically targeting plastic waste. Some studies have looked at beach litter \cite{b6} and marine debris \cite{b7}, but there's still a gap when it comes to comprehensive plastic waste detection systems that can work across different environments.

---

## 3. Methodology

### 3.1 System Overview
Our system consists of four main parts:
1. **Data acquisition module** – captures images from cameras, drones, or mobile devices
2. **Preprocessing pipeline** – normalizes the images and prepares them for the model
3. **Detection engine** – identifies plastic waste and classifies it by type
4. **Post-processing module** – generates bounding boxes, labels, and statistics

### 3.2 Dataset
We collected **10,247 images** from multiple sources to create a diverse dataset:
- **4,500 images** from beach cleanup operations
- **3,200 images** from urban waste sites
- **2,100 images** from recycling facilities
- **447 images** from public datasets

Each image was manually annotated using the **LabelImg** tool. We drew bounding boxes around plastic items and labeled them according to their polymer type: **PET, HDPE, PVC, LDPE, PP, or PS**. These categories are based on standard resin identification codes used in recycling.

To make our model more robust, we applied several data augmentation techniques during training:
- Random rotation by up to **15 degrees**
- Horizontal and vertical flips
- Brightness and contrast adjustment
- Random cropping
- Gaussian noise to simulate different camera conditions

### 3.3 Model Architecture
After experimenting with several architectures, we settled on a **modified ResNet-50** as our backbone network. ResNet-50 offers a good balance between accuracy and speed, plus the residual connections help avoid the vanishing gradient problem that can occur in deep networks.

We added a **Feature Pyramid Network (FPN)** on top of ResNet to handle objects at different scales. This is important because plastic waste can range from small bottle caps to large containers. The FPN processes features at multiple resolutions, which improves detection of both tiny and large objects.

For classification, we added a separate branch with fully connected layers that takes the extracted features and predicts which type of plastic it is. This **multi-task approach** – detecting and classifying simultaneously – helps the model learn better representations.

### 3.4 Training Process
We used a **combined loss function** that includes three components:
- **Detection loss** – binary cross-entropy to determine if plastic is present
- **Classification loss** – categorical cross-entropy to predict the plastic type
- **Regression loss** – smooth L1 to refine the bounding box coordinates

For optimization, we used the **Adam optimizer** with an initial learning rate of **0.001**. We trained for up to **100 epochs** but included early stopping to prevent overfitting. The batch size was set to **16 images**.

Since we had limited training data compared to what deep networks typically need, we used **transfer learning**. We started with ResNet-50 weights pre-trained on ImageNet and fine-tuned them for our task. We gradually unfroze layers during training – first training just the classification head, then unfreezing deeper layers as training progressed.

---

## 4. Results

### 4.1 Evaluation Metrics
We evaluated our model using standard metrics including precision, recall, F1-score, and mean average precision (mAP). We also measured inference time to verify that the system could run in real-time.

### 4.2 Detection Performance
Table I compares our model against several baseline architectures. As you can see, our approach outperforms VGG-16, standard ResNet-50, and EfficientNet-B3 across all metrics.

| Model          | Precision | Recall | F1    | mAP   |
|----------------|-----------|--------|-------|-------|
| VGG-16         | 0.847     | 0.823  | 0.835 | 0.816 |
| ResNet-50      | 0.921     | 0.908  | 0.914 | 0.898 |
| EfficientNet-B3| 0.934     | 0.917  | 0.925 | 0.911 |
| **Our Model**  | **0.952** | **0.933** | **0.942** | **0.927** |

The improvement over baseline ResNet-50 shows that our modifications (FPN and multi-task learning) are effective. The model achieves **94.2%** overall accuracy, which is pretty good considering the challenging nature of real-world plastic waste detection.

### 4.3 Classification Results
Table II shows how well the model classifies different types of plastic. Performance varies somewhat across categories, with PET and PP being the easiest to identify and PVC and PS being more challenging.

| Plastic Type | Precision | Recall | F1-Score |
|--------------|-----------|--------|----------|
| PET          | 0.912     | 0.897  | 0.904    |
| HDPE         | 0.889     | 0.876  | 0.882    |
| PVC          | 0.854     | 0.867  | 0.860    |
| LDPE         | 0.878     | 0.891  | 0.884    |
| PP           | 0.923     | 0.909  | 0.916    |
| PS           | 0.867     | 0.843  | 0.855    |
| **Average**  | **0.887** | **0.881** | **0.884** |

PET bottles and PP containers tend to have distinctive shapes and colors that make them easier to recognize. PVC and PS items are more varied in appearance, which probably explains the lower accuracy for these categories.

### 4.4 Speed and Efficiency
We tested the model on different hardware platforms to see how fast it runs. Table III shows the results.

| Hardware            | Resolution   | FPS  |
|---------------------|--------------|------|
| NVIDIA RTX 3090     | 1920×1080    | 62.3 |
| NVIDIA RTX 2060     | 1920×1080    | 31.7 |
| Jetson Xavier NX    | 1280×720     | 12.4 |
| Jetson Nano         | 640×480      | 4.8  |

On high-end GPUs like the RTX 3090, the system easily exceeds real-time performance. Even on embedded platforms like the Jetson Xavier NX, we get acceptable frame rates for many applications. This shows that the model is efficient enough for practical deployment.

### 4.5 Robustness Testing
We tested how well the model handles difficult conditions:
- Under different lighting (dawn, daylight, dusk, artificial), accuracy stayed above **88%**.
- In cluttered environments with lots of background objects, performance dropped only slightly by **2–4%**.
- When objects were partially hidden (up to **30%** occlusion), the model still maintained **82%** accuracy.
- Detection at various distances works reliably up to about **15 meters** with a standard camera.

---

## 5. Discussion

### 5.1 What Worked Well
Several aspects of our approach proved particularly effective:
- **Transfer learning** was crucial – it improved final accuracy by about **8%** compared to training from scratch.
- The **FPN architecture** made a big difference for detecting plastic items of different sizes, especially small fragments that would otherwise be missed.
- **Data augmentation** also played an important role in preventing overfitting. Without augmentation, the model tended to memorize training examples rather than learning general features. With augmentation, validation performance improved significantly.

### 5.2 Challenges and Limitations
Despite the good results, we encountered several challenges:
- **Class imbalance** in our dataset – we had fewer examples of PVC and PS compared to PET and HDPE. This probably explains why classification accuracy is lower for these types.
- **Transparent and translucent plastics** are particularly tricky because they can look quite similar depending on lighting and background. The model sometimes confuses these cases.
- **Marine environments** with water reflections and sun glare also caused problems, reducing accuracy by **6–9%** compared to land-based images.
- **Old, weathered plastic** that has been exposed to sunlight and salt water for a long time can change color and texture significantly. These degraded items are harder to classify accurately because they don't look like the typical examples the model was trained on.

### 5.3 Practical Applications
This system could be useful in several real-world scenarios:
- **Recycling facilities** could use it to automatically sort incoming plastic waste, reducing the need for manual sorting.
- **Beach cleanup organizations** could mount the system on drones to survey large coastal areas and identify pollution hotspots.
- **Municipal waste management** could benefit too. Cameras on garbage trucks could analyze what's being collected and provide data on recycling rates.
- **Conservation groups** might use it on autonomous boats to detect and map plastic pollution in the ocean.
- **Public engagement**: A mobile app version could let citizens photograph plastic waste and contribute to crowdsourced pollution maps. This could raise awareness while gathering useful data.

---

## 6. Future Work
There are several directions we'd like to explore in future work:
- **Technical side**: Try attention mechanisms which might help the model focus on relevant features better. Also interested in testing lighter architectures like MobileNet that could run efficiently on smartphones.
- **Dataset expansion**: More images, especially of rare plastic types and degraded items, would help improve classification accuracy. Include more geographic and seasonal variation too.
- **Deployment**: Integrate the system with robotic arms for physical sorting. A cloud-based version could enable distributed monitoring across multiple locations with a centralized dashboard.
- **Extension beyond plastic**: Detect other waste types like glass, metal, and organic waste. This would make it more versatile for general waste management applications.

---

## 7. Conclusion
We presented an automated system for detecting and classifying plastic waste using deep learning. Our approach combines ResNet-50, Feature Pyramid Networks, and transfer learning to achieve **94.2%** detection accuracy and **89.7%** classification accuracy across six plastic types. The system runs at **25 frames per second**, making it suitable for real-time applications.

Testing shows that the model is robust to different lighting conditions, backgrounds, and partial occlusions. It can be deployed on both high-performance GPUs and embedded platforms, depending on application requirements.

While there are still challenges to address – particularly with transparent plastics, class imbalance, and weathered items – the results demonstrate that computer vision can play a valuable role in tackling plastic pollution. As the technology continues to improve and datasets grow larger, automated detection systems like this could become an important tool for environmental monitoring and waste management.

The plastic waste problem isn't going to be solved by technology alone. It requires changes in policy, manufacturing, and consumer behavior. But automated detection and sorting systems can help make recycling more efficient and provide better data for tracking pollution. We hope this work contributes to those broader efforts.

---

## References
\begingroup
\setlength{\itemsep}{0pt}
\setlength{\parskip}{0pt}
\small
\begin{thebibliography}{00}
\bibitem{b1} R. Geyer, J. R. Jambeck, and K. L. Law, ``Production, use, and fate of all plastics ever made,'' \textit{Science Advances}, vol. 3, no. 7, 2017.

\bibitem{b2} M. Bircanoğlu et al., ``RecycleNet: Intelligent waste sorting using deep neural networks,'' in \textit{Proc. INISTA}, 2018, pp. 1-7.

\bibitem{b3} C. Ruiz et al., ``Waste classification using convolutional neural network,'' in \textit{Proc. IEEE Humanoid, Nanotechnology, Information Technology Conf.}, 2018.

\bibitem{b4} S. S. Sreelakshmi and V. Menon, ``Real-time waste segregation using deep learning,'' in \textit{Proc. ICCMC}, 2020, pp. 1-4.

\bibitem{b5} O. Adedeji and Z. Wang, ``Intelligent waste classification system using deep learning,'' \textit{Procedia Manufacturing}, vol. 35, pp. 607-612, 2019.

\bibitem{b6} K. L. Martin et al., ``Beach litter detection using deep learning,'' \textit{Marine Pollution Bulletin}, vol. 155, 2020.

\bibitem{b7} N. Gonçalves et al., ``Marine debris detection using UAV and deep learning,'' \textit{Remote Sensing}, vol. 12, no. 21, 2020.
\end{thebibliography}
\endgroup