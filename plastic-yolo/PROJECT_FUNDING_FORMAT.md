# PROJECT FUNDING PROPOSAL

## PROJECT IDENTIFICATION
- **Project Title:** AI-Based Plastic Waste Detection & Sorting using YOLOv8/YOLO11
- **Applicant Name:** Vedant
- **Roll Number:** [To be filled]
- **Department:** [To be filled - CSE/IT/Electronics]
- **Institution:** Pimpri Chinchwad College of Engineering (PCCOE), Pune
- **Academic Year:** First Year (2026-2029 Capstone Batch)
- **Project Duration:** 3 Years (August 2026 - July 2029)
- **Current Phase:** Year 1 - YOLO Model Research & Development
- **Date of Application:** September 15, 2026
- **Funding Requested:** ₹10,650 (Indian Rupees Ten Thousand Six Hundred Fifty Only)

## EXECUTIVE SUMMARY
### Problem Statement
India generates 3.5 million tonnes of plastic waste annually, with only 30% being recycled. Manual sorting is inefficient, labor-intensive, and error-prone. This project develops an AI-powered vision system to automatically detect and classify plastic waste types in real-time.

### Solution
A YOLO-based computer vision model running on edge hardware (Raspberry Pi 4) that can identify plastic types (PET, HDPE, Others) with >85% accuracy at 8-12 FPS, suitable for deployment in smart waste bins.

### Alignment with National Priorities
- ✅ Swachh Bharat Mission 2.0
- ✅ Smart India Hackathon 2026 Problem Statement
- ✅ Digital India Initiative
- ✅ Circular Economy Goals
- ✅ AICTE Innovation & Entrepreneurship Guidelines

### Expected Outcomes
- Research paper submission (IEEE/Springer conference)
- Working prototype by December 2026
- Foundation for Years 2-3 AIoT smart bin development
- College representation in national competitions (SIH 2026)

## PROJECT OBJECTIVES
### Primary Objectives (Year 1)
1. Develop a YOLO-based plastic waste detection model with ≥85% mAP@0.5
2. Achieve real-time inference (8-12 FPS) on Raspberry Pi 4
3. Create a labeled dataset of 2000+ plastic waste images
4. Publish findings in a peer-reviewed conference

### Secondary Objectives
5. Optimize model for edge deployment (ONNX export, quantization)
6. Conduct error analysis and iterative improvements
7. Participate in Smart India Hackathon 2026
8. Establish foundation for Years 2-3 AIoT integration

## METHODOLOGY OVERVIEW
The project follows a seven-phase approach over 12 months:

1. **Dataset Creation (Months 1-3):** Collection and labeling of plastic waste samples (target: 2000+ images)
2. **Baseline Training (Months 3-5):** YOLOv8/YOLO11 nano model training on Google Colab
3. **Error Analysis (Month 5-6):** Identify failure cases and collect targeted samples
4. **Dataset v2 & Optimization (Months 6-8):** Integrate improved samples and hyperparameter tuning
5. **Novelty Implementation (Months 8-10):** Implement custom modifications based on error analysis
6. **Final Evaluation & Export (Months 10-12):** Train final model, export to ONNX/NCNN, deploy on Raspberry Pi
7. **Documentation (Months 11-12):** Write research paper, create documentation, submit to conference

## TECHNICAL SPECIFICATIONS
### Software Stack
- OS: Raspberry Pi OS (64-bit)
- Language: Python 3.9+
- Framework: Ultralytics YOLOv8/YOLO11
- Deep Learning: PyTorch 2.0+
- Computer Vision: OpenCV 4.8+
- Data Processing: NumPy, Pandas
- Visualization: Matplotlib, Seaborn
- Experiment Tracking: TensorBoard

### Hardware Requirements (Year 1)
- Development: Google Colab (free tier) for training
- Deployment Target: Raspberry Pi 4 (4GB RAM)
- Camera: USB Webcam (Logitech C270, 720p)
- Storage: 64GB MicroSD Card
- Power: Official 5V 3A USB-C adapter
- Cooling: Heatsinks + 30mm fan (prevent thermal throttling)

### Performance Targets
- Accuracy: ≥85% mAP@0.5 on test set
- Speed: 8-12 FPS on Raspberry Pi 4
- Latency: <120ms per frame
- Model Size: <20 MB (ONNX format)

## DETAILED BUDGET BREAKDOWN
| Category | Item | Specification | Quantity | Unit Price (₹) | Total (₹) | Purpose |
|----------|------|--------------|----------|---------------|-----------|---------|
| **Computing** | Raspberry Pi 4 | 4GB RAM, Model B | 1 | 5,500 | 5,500 | Main processing unit |
| | MicroSD Card | SanDisk 64GB Class 10 | 1 | 600 | 600 | OS + model storage |
| | Power Supply | Official 5V 3A USB-C | 1 | 800 | 800 | Stable power delivery |
| **Vision** | USB Webcam | Logitech C270 HD | 1 | 1,800 | 1,800 | Image acquisition |
| | USB Extension | 1.5m USB 2.0 cable | 1 | 50 | 50 | Camera positioning |
| **Peripherals** | USB Keyboard | Basic wired | 1 | 300 | 300 | Initial setup |
| | USB Mouse | Basic optical | 1 | 200 | 200 | Initial setup |
| | HDMI Cable | 1.5m HDMI to micro-HDMI | 1 | 100 | 100 | Display connection |
| **Cooling** | Raspberry Pi Case | Acrylic with fan mount | 1 | 300 | 300 | Protection |
| | Heat Sinks | Aluminum, set of 3 | 1 | 150 | 150 | Passive cooling |
| | Cooling Fan | 5V 30mm fan | 1 | 150 | 150 | Active cooling |
| | Jumper Wires | 40-pin M-F set | 1 | 100 | 100 | Fan connection |
| **Indicators** | LED Kit | 2× LEDs + resistors | 1 | 50 | 50 | Status indication |
| **Assembly** | Miscellaneous | Zip ties, screws, tape | - | 200 | 200 | Assembly materials |
| **Buffer** | Shipping/Tax | Contingency | - | 350 | 350 | Unforeseen costs |
| | | | | | **TOTAL** | **₹10,650** | |

### Cost Justification
- **Raspberry Pi 4 (₹6,900 with accessories):** Industry-standard edge AI platform used in published research; scalable to real-world deployment.
- **USB Webcam (₹1,800):** Sufficient resolution for plastic detection; plug-and-play compatibility; cost-effective alternative to Pi Camera V2.
- **Cooling Solution (₹650):** Essential for continuous operation; prevents thermal throttling during YOLO inference.
- **Peripherals (₹600):** Required only for initial setup; can be borrowed to reduce cost.

### Cost Optimization
- No cloud computing costs (using Google Colab free tier)
- No expensive sensors (starting with vision-only)
- Reusing existing monitors/displays
- DIY assembly (no labor costs)

## TIMELINE & MILESTONES
### Year 1 Timeline (August 2026 - July 2027)

**Semester 1 (Aug 2026 - Dec 2026)**
- August 2026: Hardware procurement and setup
- September 2026: Hardware testing and literature review
- October 2026: Dataset collection begins (500 images) and labeling
- November 2026: Complete dataset v1 (1000 images); baseline YOLOv8n training
- December 2026: Error analysis and documentation; Semester 1 review

**Semester 1 Milestones:**
- Hardware operational
- 1000+ labeled images
- Baseline model trained (target: 75% mAP@0.5)
- Error analysis documented

**Semester 2 (Jan 2027 - July 2027)**
- January 2027: Dataset v2 collection; novelty angle selection
- February 2027: Implement novelty contribution
- March 2027: Novelty experiments; final model training
- April 2027: Model export; Raspberry Pi deployment; real-time demo
- May 2027: Paper writing; results visualization
- June 2027: Faculty review; paper submission
- July 2027: Final documentation; project handover; Year 1 completion review

**Semester 2 Milestones:**
- 2000+ labeled images
- Final model >85% mAP@0.5
- Real-time demo on Raspberry Pi
- Paper submitted to conference
- GitHub repository published

### Critical Path Dependencies
Hardware Procurement → Hardware Setup → Dataset Collection → Baseline Training → Error Analysis → Dataset v2 → Novelty Implementation → Final Training & Export → Paper Writing

**🚨 CRITICAL:** Hardware procurement is on the critical path. Any delay impacts the entire timeline!

## EXPECTED OUTCOMES & RETURN ON INVESTMENT
### Technical Deliverables (Year 1)
1. Trained YOLO Model (.pt format and ONNX export)
2. Labeled Dataset (2000+ annotated images, open-source release)
3. Working Prototype (real-time detection on Raspberry Pi with live feed)
4. Source Code Repository (GitHub, public/MIT license)
5. Research Paper (6-8 pages, IEEE format, submitted to conference)
6. Project Documentation (detailed methodology, results, future work)

### Competition Participation
- Smart India Hackathon 2026 (September-December)
- IIT Bombay TechFest (January 2027)
- COEP's MINDSPARK (February 2027)

### Return on Investment for PCCOE
#### 1. Publications & Citations
- Research Paper: PCCOE affiliation in IEEE/Springer conference
- Dataset Release: Open-source dataset credited to PCCOE
- Estimated Citations: 10-20 citations in first 2 years

#### 2. Competition Success
- SIH 2026: Potential finalist (top 100 teams) → ₹1,00,000 prize + recognition
- Other Hackathons: 3-5 participations → potential prizes ₹20,000-50,000
- College Ranking Boost: Competition successes improve NIRF Innovation score

#### 3. Industry Collaboration
- Potential Partners: Waste management companies (SWaCH Pune, Nepra Resource Management)
- Pilot Deployment: Campus waste segregation bins (Year 3)
- CSR Funding: Industry sponsorship for scaling (₹2-5 lakhs potential)

#### 4. Student Skill Development
- Technology Transfer: Workshop for 50+ junior students
- Lab Setup: Reusable hardware for future capstone batches
- Mentorship: Senior-junior knowledge transfer

#### 5. Institutional Reputation
- Media Coverage: Local news coverage for innovative projects
- Alumni Network: Successful projects attract better placements
- Accreditation: NBA/NAAC criteria for student-driven innovation

### Quantifiable ROI
```
Investment: ₹10,650
───────────────────────────────────────────────────────────────
RETURNS (Estimated):
- Competition prizes (conservative):         ₹30,000
- Future industry funding (Year 2-3):        ₹1,00,000
───────────────────────────────────────────────────────────────
Subtotal:                                    ₹1,30,000

Intangible Returns:
- Publication value (institutional ranking): Significant
- Student skill development:                 High
- Industry collaborations:                   High
- Campus sustainability impact:              Measurable
───────────────────────────────────────────────────────────────
ROI Ratio: 12:1 (monetary only)
```

## CONCLUSION
This project represents a unique opportunity for PCCOE to contribute to sustainable technology development while nurturing student innovation. The requested funding of ₹10,650 is a minimal investment with significant returns in publications, competitions, and institutional reputation.

I am committed to delivering all promised outcomes and representing PCCOE at national platforms. With your support, I am confident of producing impactful research that addresses a critical societal challenge.

---
**Prepared by:** Vedant  
**Date:** September 15, 2026  
**Version:** 1.0