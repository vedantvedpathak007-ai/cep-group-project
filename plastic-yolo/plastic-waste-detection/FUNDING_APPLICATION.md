# College Funding Application Package
## AI-Based Plastic Waste Detection & Sorting Project

**Student Name:** Vedant  
**Institution:** PCCOE Pune  
**Department:** [Your Department - CSE/IT/Electronics]  
**Year:** First Year (2026-2029 Capstone)  
**Project Duration:** 3 Years  
**Current Phase:** Year 1 - YOLO Model Research & Development  
**Funding Request:** ₹10,650  
**Application Date:** September 15, 2026

---

## 📋 Table of Contents

1. [Executive Summary](#executive-summary)
2. [Formal Application Letter](#formal-application-letter)
3. [Project Proposal](#project-proposal)
4. [Budget Breakdown](#budget-breakdown)
5. [Expected Outcomes & ROI](#expected-outcomes--roi)
6. [Timeline & Milestones](#timeline--milestones)
7. [Supporting Documents Checklist](#supporting-documents-checklist)
8. [Submission Guide](#submission-guide)

---

## Executive Summary

**Project Title:** AI-Based Plastic Waste Detection & Sorting using YOLOv8/YOLO11

**Problem Statement:**  
India generates 3.5 million tonnes of plastic waste annually, with only 30% being recycled. Manual sorting is inefficient, labor-intensive, and error-prone. This project develops an AI-powered vision system to automatically detect and classify plastic waste types in real-time.

**Solution:**  
A YOLO-based computer vision model running on edge hardware (Raspberry Pi 4) that can identify plastic types (PET, HDPE, Others) with >85% accuracy at 8-12 FPS, suitable for deployment in smart waste bins.

**Alignment with National Priorities:**
- ✅ Swachh Bharat Mission 2.0
- ✅ Smart India Hackathon 2026 Problem Statement
- ✅ Digital India Initiative
- ✅ Circular Economy Goals
- ✅ AICTE Innovation & Entrepreneurship Guidelines

**Funding Request:** ₹10,650 (Hardware components for Year 1 research)

**Expected Outcomes:**
- Research paper submission (IEEE/Springer conference)
- Working prototype by December 2026
- Foundation for Years 2-3 AIoT smart bin development
- College representation in national competitions (SIH 2026)

---

## Formal Application Letter

```
Date: September 15, 2026

To,
The Coordinator
Innovation & Entrepreneurship Cell / R&D Cell
Pimpri Chinchwad College of Engineering
Pune - 411044

Subject: Request for Project Funding - AI-Based Plastic Waste Detection System

Respected Sir/Madam,

I, Vedant, a student of [Department Name], Year [Current Year], am writing 
to request financial support for my three-year capstone project titled 
"AI-Based Plastic Waste Detection & Sorting using Deep Learning."

PROJECT OVERVIEW:
This project aims to develop an intelligent vision system capable of 
automatically detecting and classifying plastic waste types in real-time 
using state-of-the-art YOLO (You Only Look Once) deep learning models. 
The system will run on cost-effective edge hardware (Raspberry Pi) and 
serves as the foundation for a future AIoT Smart Bin.

YEAR 1 FOCUS (Current Request):
The first year focuses on core computer vision research - dataset 
collection, model training, and performance optimization. This requires 
hardware components for development and testing.

FUNDING REQUEST: ₹10,650
This covers:
- Raspberry Pi 4 computing platform
- USB camera for vision input
- Cooling and protective enclosure
- Basic peripherals for initial setup

ALIGNMENT WITH INSTITUTIONAL GOALS:
This project directly supports:
1. PCCOE's vision for innovation-driven education
2. Participation in Smart India Hackathon 2026
3. Research publication with college affiliation
4. Practical solutions for campus waste management
5. Student skill development in AI/ML and IoT

EXPECTED OUTCOMES:
- Research paper at IEEE/Springer conference (with PCCOE affiliation)
- Working prototype demonstrating 85%+ accuracy
- Competition participation (SIH 2026, hackathons)
- Knowledge transfer to junior students through workshops
- Potential patent filing in Year 3

RETURN ON INVESTMENT FOR COLLEGE:
1. Enhanced institutional reputation through publications
2. Competition wins and recognitions
3. Industry collaboration opportunities (waste management sector)
4. Demonstration project for campus sustainability initiatives
5. Foundation for future student projects in waste management

I have attached a detailed project proposal, budget breakdown, timeline, 
and vendor quotations for your review. I am committed to delivering 
measurable outcomes and representing PCCOE at national forums.

I kindly request your approval for this funding to commence work on this 
socially relevant and technically challenging project.

Thank you for considering my application. I am available for any 
clarifications or presentations as required.

Yours sincerely,

Vedant
Roll No: [Your Roll Number]
Department: [Your Department]
Email: [Your Email]
Contact: [Your Phone Number]

Enclosures:
1. Detailed Project Proposal (8 pages)
2. Budget Breakdown with Vendor Quotations
3. Project Timeline (12 months)
4. Faculty Guide Recommendation Letter (if available)
5. Smart India Hackathon 2026 Problem Statement Reference
```

---

## Project Proposal

### 1. Introduction

**Background:**  
Plastic waste management is a critical environmental challenge. India's per-capita plastic consumption has doubled in the past five years, with improper segregation leading to low recycling rates. Manual sorting at waste management facilities is inefficient and exposes workers to health hazards.

**Motivation:**  
Automated plastic detection and sorting can:
- Increase recycling efficiency by 40-60%
- Reduce human exposure to hazardous waste
- Improve material recovery quality
- Lower operational costs for waste management facilities

**Technological Approach:**  
Recent advances in computer vision (YOLO family) enable real-time object detection on edge devices. This project leverages YOLOv8/YOLO11 for accurate plastic type classification on cost-effective hardware.

---

### 2. Objectives

#### Primary Objectives (Year 1):
1. Develop a YOLO-based plastic waste detection model with ≥85% mAP@0.5
2. Achieve real-time inference (8-12 FPS) on Raspberry Pi 4
3. Create a labeled dataset of 2000+ plastic waste images
4. Publish findings in a peer-reviewed conference

#### Secondary Objectives:
5. Optimize model for edge deployment (ONNX export, quantization)
6. Conduct error analysis and iterative improvements
7. Participate in Smart India Hackathon 2026
8. Establish foundation for Years 2-3 AIoT integration

---

### 3. Literature Review (Summary)

**Key Papers Referenced:**
1. "Real-Time Waste Classification using Deep Learning" (IEEE 2024)
2. "YOLOv8 for Recyclable Material Detection" (MDPI 2025)
3. "Edge AI for Waste Management Systems" (Springer 2025)

**Research Gap:**  
Most existing systems use high-end GPUs or cloud processing, making them unsuitable for distributed deployment in waste bins. This project focuses on edge-optimized models for real-world applicability.

**Novelty Angle (To be finalized in Semester 2):**
- Multi-spectral fusion (RGB + NIR sensor)
- Lightweight attention mechanisms for YOLO
- Domain adaptation for Indian plastic types

---

### 4. Methodology

#### Phase 1: Dataset Creation (Months 1-3)
- **Collection:** Photograph plastic waste samples (PET bottles, HDPE containers, mixed plastics)
- **Labeling:** Use Roboflow for bounding box annotation
- **Classes:** 3 categories (PET, HDPE, Other)
- **Target:** 2000+ images, augmented to 10,000+ training samples
- **Split:** 70% train, 20% validation, 10% test

#### Phase 2: Baseline Training (Months 3-5)
- **Framework:** Ultralytics YOLOv8/YOLO11
- **Model:** Nano variant (5-7 million parameters)
- **Training:** 100 epochs, batch size 16, image size 640×640
- **Hardware:** Google Colab (free T4 GPU)
- **Metrics:** mAP@0.5, mAP@0.5:0.95, Precision, Recall, Inference time

#### Phase 3: Error Analysis (Month 5-6)
- Identify failure cases (confusion between classes, occlusion, lighting)
- Collect targeted samples to address errors
- Document failure modes for novelty contribution

#### Phase 4: Dataset v2 & Optimization (Months 6-8)
- Integrate improved samples
- Experiment with augmentation strategies (albumentations)
- Hyperparameter tuning (learning rate, anchors, mosaic augmentation)

#### Phase 5: Novelty Implementation (Months 8-10)
- Select novelty angle based on error analysis
- Implement custom modifications to YOLO architecture or training
- Conduct ablation studies

#### Phase 6: Final Evaluation & Export (Months 10-12)
- Train final model on complete dataset
- Export to ONNX/NCNN for Raspberry Pi deployment
- Benchmark on Pi 4 (FPS, latency, accuracy)
- Deploy real-time inference demo

#### Phase 7: Documentation (Months 11-12)
- Write research paper (6-8 pages, IEEE format)
- Create project documentation
- Prepare presentation for faculty review
- Submit to conference (target: IEEE INDICON 2027 or similar)

---

### 5. Technical Specifications

#### Software Stack:
- **OS:** Raspberry Pi OS (64-bit)
- **Language:** Python 3.9+
- **Framework:** Ultralytics YOLOv8/YOLO11
- **Deep Learning:** PyTorch 2.0+
- **Computer Vision:** OpenCV 4.8+
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib, Seaborn
- **Experiment Tracking:** TensorBoard

#### Hardware Requirements (Year 1):
- **Development:** Google Colab (free tier) for training
- **Deployment Target:** Raspberry Pi 4 (4GB RAM)
- **Camera:** USB Webcam (Logitech C270, 720p)
- **Storage:** 64GB MicroSD Card
- **Power:** Official 5V 3A USB-C adapter
- **Cooling:** Heatsinks + 30mm fan (prevent thermal throttling)

#### Performance Targets:
- **Accuracy:** ≥85% mAP@0.5 on test set
- **Speed:** 8-12 FPS on Raspberry Pi 4
- **Latency:** <120ms per frame
- **Model Size:** <20 MB (ONNX format)

---

### 6. Expected Challenges & Mitigation

| Challenge | Mitigation Strategy |
|-----------|-------------------|
| Limited training data | Use public datasets (Roboflow Universe) + manual collection |
| Class imbalance | Weighted loss functions, oversampling rare classes |
| Raspberry Pi limited compute | Use Nano models, INT8 quantization, ONNX optimization |
| Lighting variations in real bins | Augmentation (brightness, contrast), collect diverse samples |
| Occlusion/overlap of items | Multi-scale training, test-time augmentation |
| Generalization to new plastic types | Transfer learning, domain adaptation techniques |

---

### 7. Social & Environmental Impact

**Direct Benefits:**
- **Environmental:** Improved recycling rates → reduced landfill waste
- **Economic:** Lower sorting costs for waste management facilities
- **Health:** Reduced human exposure to hazardous waste
- **Circular Economy:** Better material recovery → sustainable manufacturing

**Alignment with UN SDGs:**
- SDG 11: Sustainable Cities and Communities
- SDG 12: Responsible Consumption and Production
- SDG 13: Climate Action (waste reduction)

**Local Impact (PCCOE Campus):**
- Potential deployment in campus waste bins (Year 3)
- Student awareness through project demonstrations
- Collaboration with campus facilities management

---

## Budget Breakdown

### Detailed Cost Breakdown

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
| | | | | **TOTAL** | **₹10,650** | |

### Vendor Quotations

**Option 1: robu.in (Recommended)**
```
Raspberry Pi 4 Starter Kit (Pi + Case + SD + Power + Heatsinks): ₹6,500
Logitech C270 Webcam: ₹1,800
Cooling Fan + Accessories: ₹300
Miscellaneous: ₹350
───────────────────────────────────────────────────────────────
TOTAL: ₹8,950 (SAVES ₹1,700 via bundle!)
```

**Option 2: Amazon.in**
```
Individual components as per table above: ₹10,650
```

**Option 3: Hybrid Approach**
```
Pi Starter Kit from robu.in: ₹6,500
Webcam from Amazon.in: ₹1,800
Accessories from local shop: ₹700
───────────────────────────────────────────────────────────────
TOTAL: ₹9,000 (SAVES ₹1,650)
```

### Cost Justification

**Why This Budget?**

1. **Raspberry Pi 4 (₹6,900 with accessories):**
   - Industry-standard edge AI platform
   - Used in published research papers
   - Scalable to real-world deployment
   - Alternative options (Arduino, ESP32) lack compute for YOLO

2. **USB Webcam (₹1,800):**
   - Sufficient resolution for plastic detection
   - Plug-and-play compatibility
   - Alternative (Pi Camera V2) costs ₹2,200
   - Chosen for cost-effectiveness

3. **Cooling Solution (₹650):**
   - Essential for continuous operation
   - Pi 4 reaches 80°C under YOLO inference
   - Prevents thermal throttling (performance loss)

4. **Peripherals (₹600):**
   - Required only for initial setup
   - Can be borrowed to reduce cost to ₹9,850

**Cost Optimization:**
- No cloud computing costs (using Google Colab free tier)
- No expensive sensors (starting with vision-only)
- Reusing existing monitors/displays
- DIY assembly (no labor costs)

---

## Expected Outcomes & ROI

### Deliverables (Year 1)

#### Technical Deliverables:
1. ✅ **Trained YOLO Model**
   - Weights file (.pt format)
   - ONNX export for deployment
   - Performance >85% mAP@0.5

2. ✅ **Labeled Dataset**
   - 2000+ annotated images
   - Open-source release (with college attribution)
   - Usable by future students

3. ✅ **Working Prototype**
   - Real-time detection on Raspberry Pi
   - Live camera feed with bounding boxes
   - Classification confidence scores

4. ✅ **Source Code Repository**
   - GitHub repository (public/MIT license)
   - Documentation and README
   - Training/inference scripts

5. ✅ **Research Paper**
   - 6-8 pages, IEEE format
   - Submitted to conference (INDICON/ICACCI/similar)
   - PCCOE affiliation

6. ✅ **Project Documentation**
   - Detailed methodology
   - Results and analysis
   - Future work recommendations

#### Competition Participation:
- ✅ Smart India Hackathon 2026 (September-December)
- ✅ IIT Bombay TechFest (January 2027)
- ✅ COEP's MINDSPARK (February 2027)

### Return on Investment for PCCOE

#### 1. Publications & Citations
- **Research Paper:** PCCOE affiliation in IEEE/Springer conference
- **Dataset Release:** Open-source dataset credited to PCCOE
- **Estimated Citations:** 10-20 citations in first 2 years (based on similar projects)

#### 2. Competition Success
- **SIH 2026:** Potential finalist (top 100 teams) → ₹1,00,000 prize + recognition
- **Other Hackathons:** 3-5 participations → potential prizes ₹20,000-50,000
- **College Ranking Boost:** Competition successes improve NIRF Innovation score

#### 3. Industry Collaboration
- **Potential Partners:** Waste management companies (SWaCH Pune, Nepra Resource Management)
- **Pilot Deployment:** Campus waste segregation bins (Year 3)
- **CSR Funding:** Industry sponsorship for scaling (₹2-5 lakhs potential)

#### 4. Student Skill Development
- **Technology Transfer:** Workshop for 50+ junior students
- **Lab Setup:** Reusable hardware for future capstone batches
- **Mentorship:** Senior-junior knowledge transfer

#### 5. Institutional Reputation
- **Media Coverage:** Local news coverage for innovative projects
- **Alumni Network:** Successful projects attract better placements
- **Accreditation:** NBA/NAAC criteria for student-driven innovation

### Quantifiable ROI

```
Investment: ₹10,650
───────────────────────────────────────────────────────────────
RETURNS (Estimated):

Direct Monetary Returns:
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

---

## Timeline & Milestones

### Year 1 Timeline (August 2026 - July 2027)

#### **Semester 1 (Aug 2026 - Dec 2026)**

**August 2026:**
- Week 1-2: Project structure setup ✅ (Done)
- Week 3-4: **Hardware procurement (FUNDING NEEDED)**

**September 2026:**
- Week 1: Hardware setup and testing
- Week 2-4: Literature review completion

**October 2026:**
- Week 1-2: Dataset collection begins (target: 500 images)
- Week 3-4: Labeling with Roboflow (200 images/week)

**November 2026:**
- Week 1-2: Complete dataset v1 (1000 images)
- Week 3: Baseline YOLOv8n training (Google Colab)
- Week 4: Initial results and evaluation

**December 2026:**
- Week 1-2: Error analysis and documentation
- Week 3: Dataset v2 planning (target improvements)
- Week 4: Semester 1 review with faculty

**Semester 1 Milestones:**
- ✅ Hardware operational
- ✅ 1000+ labeled images
- ✅ Baseline model trained (target: 75% mAP@0.5)
- ✅ Error analysis documented

---

#### **Semester 2 (Jan 2027 - July 2027)**

**January 2027:**
- Week 1-2: Dataset v2 collection (additional 500 images)
- Week 3-4: Novelty angle selection (based on error analysis)

**February 2027:**
- Week 1-4: Implement novelty contribution
  - Option A: NIR sensor fusion
  - Option B: Lightweight attention mechanism
  - Option C: Domain adaptation technique

**March 2027:**
- Week 1-2: Novelty experiments and ablation studies
- Week 3-4: Final model training (complete dataset)

**April 2027:**
- Week 1: Model export to ONNX/NCNN
- Week 2: Raspberry Pi deployment and benchmarking
- Week 3: Real-time inference demo development
- Week 4: Performance optimization

**May 2027:**
- Week 1-2: Paper writing (draft)
- Week 3-4: Results visualization and tables

**June 2027:**
- Week 1-2: Faculty review and revisions
- Week 3: Paper submission to conference
- Week 4: Demo video and presentation preparation

**July 2027:**
- Week 1-2: Final documentation
- Week 3: Project handover (code, models, dataset)
- Week 4: Year 1 completion review

**Semester 2 Milestones:**
- ✅ 2000+ labeled images
- ✅ Final model >85% mAP@0.5
- ✅ Real-time demo on Raspberry Pi
- ✅ Paper submitted to conference
- ✅ GitHub repository published

---

### Critical Path Dependencies

```
Hardware Procurement (Week 0)
         ↓
Hardware Setup (Week 1-2)
         ↓
Dataset Collection (Month 1-3) → Baseline Training (Month 3-4)
         ↓                              ↓
Error Analysis (Month 5) → Dataset v2 (Month 6-7)
         ↓
Novelty Implementation (Month 8-9)
         ↓
Final Training & Export (Month 10)
         ↓
Paper Writing (Month 11-12)
```

**🚨 CRITICAL:** Hardware procurement is on the critical path. Any delay impacts the entire timeline!

---

## Supporting Documents Checklist

### Documents to Attach with Application

#### 1. ✅ This Application Package (FUNDING_APPLICATION.md)
- Contains all sections above

#### 2. ✅ Budget Breakdown with Vendor Quotations
- Screenshots from robu.in showing current prices
- Amazon.in product links
- Bundle deal comparison

#### 3. ✅ Project Timeline (Gantt Chart - Optional)
- Create using Excel/Google Sheets
- Visual representation of 12-month plan

#### 4. ✅ Hardware List (HARDWARE_LIST.md)
- Detailed specifications
- Already created in your project

#### 5. ✅ Purchase Timeline (PURCHASE_TIMELINE.md)
- 4-week procurement plan
- Already created in your project

#### 6. ⚠️ Faculty Guide Recommendation Letter
- **Action Required:** Request from your project guide
- Template provided in next section

#### 7. ⚠️ Smart India Hackathon 2026 Problem Statement
- **Action Required:** Download from SIH portal
- Highlight relevant problem statement on waste management

#### 8. ⚠️ Similar Projects References (Optional but Recommended)
- Find 2-3 published papers on similar work
- Show that this is research-worthy

#### 9. ⚠️ Student ID Card Copy
- Xerox of your college ID

#### 10. ⚠️ Project Registration Form (If required by college)
- Check with Innovation Cell for format

---

### Faculty Guide Recommendation Letter Template

```
[Print on college letterhead if possible]

Date: September __, 2026

To,
The Coordinator
Innovation & Entrepreneurship Cell
Pimpri Chinchwad College of Engineering
Pune - 411044

Subject: Recommendation for Project Funding - Student Vedant

Dear Sir/Madam,

I am writing to recommend Mr./Ms. Vedant's capstone project titled 
"AI-Based Plastic Waste Detection & Sorting" for financial support 
from the college Innovation Cell.

As the faculty guide for this project, I have reviewed the proposal 
and find it technically sound, socially relevant, and well-aligned 
with the institution's research objectives.

KEY STRENGTHS OF THIS PROJECT:
1. Addresses a real-world problem (waste management crisis)
2. Uses state-of-the-art technology (YOLOv8/YOLO11 deep learning)
3. Feasible within undergraduate scope (clear milestones)
4. Strong publication potential (IEEE/Springer conferences)
5. Competition-ready (Smart India Hackathon 2026)

The student has demonstrated:
- Strong motivation and research aptitude
- Clear understanding of technical requirements
- Realistic timeline and budget planning
- Commitment to deliverables (paper, prototype, open-source code)

TECHNICAL ASSESSMENT:
The proposed methodology is standard in computer vision research. 
The hardware requirements are minimal yet sufficient. The three-year 
timeline allows for iterative improvements and publication.

EXPECTED OUTCOMES:
- Research publication with PCCOE affiliation
- Working prototype demonstrating practical viability
- Competition participation bringing recognition to the institution
- Reusable dataset and code for future student projects

I strongly recommend approving the requested funding of ₹10,650 for 
hardware components. This investment will enable the student to 
commence Year 1 research work and deliver measurable outcomes by 
July 2027.

I am available for any further clarifications.

Sincerely,

[Faculty Guide Name]
[Designation]
[Department]
[Email]
[Contact Number]

---
Signature: _________________
Date: _____________________
```

**Action Required:** Get this signed by your project guide!

---

## Submission Guide

### Step-by-Step Submission Process

#### **Step 1: Gather All Documents (1-2 days)**

**Checklist:**
- [ ] Print this application (8-10 pages)
- [ ] Print budget breakdown
- [ ] Attach vendor quotation screenshots
- [ ] Get faculty recommendation letter signed
- [ ] Attach SIH problem statement printout
- [ ] Attach your ID card copy
- [ ] Put all in a folder/file

---

#### **Step 2: Identify the Right Authority**

**Possible Departments at PCCOE:**
1. **Innovation & Entrepreneurship Cell (I&E Cell)** - Primary contact
2. **R&D Cell** - Research funding
3. **Department HOD** - Departmental funding
4. **Student Council / Technical Secretary** - Student project grants
5. **Principal's Office** - Major funding requests

**Action:**
- [ ] Call college office and ask: "Which department handles student project funding?"
- [ ] Get contact person name, email, and office hours
- [ ] Check if there's an online application portal

---

#### **Step 3: Submit Application**

**Method A: Physical Submission (Recommended)**
1. Visit office during working hours (11 AM - 4 PM typically)
2. Carry 2 copies (1 for them, 1 for your record with received stamp)
3. Request acknowledgment receipt with date stamp
4. Ask about review timeline (usually 1-2 weeks)

**Method B: Email Submission**
```
To: innovation@pccoepune.org (or relevant email)
Cc: your.projectguide@pccoepune.org
Subject: Project Funding Application - Plastic Waste Detection (Roll No: XXXX)

Dear [Coordinator Name],

Please find attached my application for project funding for the 
capstone project "AI-Based Plastic Waste Detection & Sorting."

Funding Requested: ₹10,650
Project Duration: 3 Years (Currently Year 1)

I have attached:
1. Detailed application (PDF)
2. Budget breakdown
3. Faculty recommendation letter
4. Project timeline

I am available for a presentation or interview at your convenience.

Looking forward to your positive response.

Thank you.

Regards,
Vedant
Roll No: [Your Roll No]
Department: [Your Dept]
Contact: [Your Phone]
Email: [Your Email]

Attachments: [List files]
```

---

#### **Step 4: Follow-Up**

**Timeline:**
- **Day 3:** Send a polite follow-up email (if no acknowledgment)
- **Day 7:** Visit office in person to check status
- **Day 14:** Escalate to HOD if no response

**Follow-Up Email Template:**
```
Subject: Follow-up: Project Funding Application (Roll No: XXXX)

Dear [Coordinator Name],

I had submitted my project funding application on [Date]. 
I wanted to follow up on the status of my request.

I am happy to provide any additional information or present 
the project in person if required.

Thank you for your time.

Regards,
Vedant
```

---

#### **Step 5: Prepare for Interview/Presentation (If Called)**

**Likely Questions:**
1. "Why should we fund your project?"
   - **Answer:** Social impact (waste management), publication potential, competition participation, ROI for college

2. "Can't you buy these components yourself?"
   - **Answer:** Student budget constraints, this funding enables timely start, college ownership of outcomes

3. "What if the project fails?"
   - **Answer:** Detailed risk mitigation, realistic goals, faculty guidance, worst-case still delivers learning outcomes

4. "What will the college get in return?"
   - **Answer:** Publication with PCCOE name, competition wins, reusable dataset/hardware, potential industry partnerships

5. "Why Raspberry Pi? Why not use college lab computers?"
   - **Answer:** Project simulates real-world deployment (edge AI), Pi enables portability, lab PCs not available 24/7

**Presentation Tips:**
- Carry laptop with project demo (even if it's just code structure)
- Show GitHub repository (proves work already started)
- Bring 1-page project summary as handout
- Dress formally (shows seriousness)
- Be confident but respectful

---

#### **Step 6: After Approval**

**If Approved (🎉):**
1. Get approval letter in writing
2. Clarify reimbursement process:
   - **Option A:** Direct payment to vendor (college orders)
   - **Option B:** Reimbursement (you buy, submit bills)
3. Keep all purchase receipts (GST invoices)
4. Submit purchase report within 7 days of buying

**If Rejected/Deferred:**
1. Ask for specific reasons in writing
2. Request what changes would make it approvable
3. Consider:
   - Reapplying with modifications
   - Seeking alternative funding (external scholarships)
   - Crowdfunding or self-funding with phased purchase

---

### Alternative Funding Sources (If College Funding Not Available)

#### 1. **External Scholarships/Grants**
- **AICTE Idea Lab:** Student innovation grants (₹10,000-50,000)
- **IEEE Student Grants:** For student members
- **DST INSPIRE:** Science project grants
- **Application:** Online portals, requires faculty endorsement

#### 2. **Competition Prize Money**
- **Strategy:** Participate in small hackathons first
- **Target:** Win ₹10,000-20,000 to self-fund
- **Timeline:** September-October 2026 hackathons

#### 3. **Crowdfunding**
- **Platforms:** Ketto, Milaap, ImpactGuru
- **Pitch:** Social impact angle (waste management)
- **Target Donors:** Alumni, local businesses, environmentalists
- **Effort:** Requires marketing and social media campaign

#### 4. **Industry Sponsorship**
- **Approach:** Local waste management companies (SWaCH Pune)
- **Pitch:** Pilot deployment opportunity, CSR alignment
- **Ask:** ₹10,000-25,000 for prototype
- **Timeline:** 2-4 weeks for corporate approvals

#### 5. **Self-Funding with Phased Purchase**
- **Month 1:** Buy only Pi + SD + Power (₹6,900)
- **Month 2:** Add webcam (₹1,800) from saved pocket money
- **Month 3:** Complete with accessories (₹950)
- **Timeline:** Spread across 3 months

---

## Appendix: Vendor Quotations

### Quotation 1: robu.in (Recommended)

**Raspberry Pi 4 Starter Kit**
- URL: https://robu.in/product/raspberry-pi-4-model-b-4gb-ram/
- Price: ₹6,499 (check current price)
- Includes: Pi 4 (4GB), Case, 64GB SD Card, Power Supply, Heatsinks, HDMI Cable
- Shipping: ₹100 (Maharashtra)
- **Total: ₹6,599**

**Logitech C270 Webcam**
- URL: https://robu.in/product/logitech-c270-hd-webcam/
- Price: ₹1,899
- Shipping: Free (club with above order)
- **Total: ₹1,899**

**Cooling Fan Kit**
- URL: https://robu.in/product/5v-cooling-fan-for-raspberry-pi/
- Price: ₹150
- **Total: ₹150**

**Miscellaneous (Wires, LEDs)**
- Estimate: ₹300

**GRAND TOTAL: ₹8,948** (SAVES ₹1,702!)

---

### Quotation 2: Amazon.in

**Raspberry Pi 4 (4GB) Official**
- ASIN: Search "B07TC2BK1X" (or current listing)
- Price: ₹5,699 (Prime delivery)

**SanDisk 64GB microSD**
- ASIN: B073JYVKNX
- Price: ₹649

**Official USB-C Power Supply**
- ASIN: B07TMPC9FG
- Price: ₹899

**Logitech C270 Webcam**
- ASIN: B008QS7K4W
- Price: ₹1,899 (check current)

**Raspberry Pi 4 Case with Fan**
- Search "Raspberry Pi 4 case fan"
- Price: ₹399

**TOTAL: ₹9,545 + ₹300 (misc) = ₹9,845**

---

### Quotation 3: Local (FC Road, Pune)

**Visit in person for:**
- Jumper wires: ₹80-100
- LEDs + resistors: ₹30-50
- USB cables: ₹50-100
- Zip ties, screws: ₹50

**Negotiation Tip:** Buy in bulk from one shop for better prices!

---

## Final Checklist Before Submission

### Document Checklist
- [ ] Application letter signed
- [ ] Detailed proposal (this document - 8+ pages)
- [ ] Budget breakdown table (1 page)
- [ ] Vendor quotations (screenshots/printed)
- [ ] Faculty recommendation letter (signed)
- [ ] SIH problem statement (printed from portal)
- [ ] Your college ID card copy
- [ ] Timeline Gantt chart (optional but impressive)

### Process Checklist
- [ ] Identified correct department (I&E Cell / R&D)
- [ ] Got contact person name and email
- [ ] Made 2 copies of entire application
- [ ] Prepared 5-minute verbal pitch
- [ ] Ready to answer "Why fund this?" question
- [ ] Have backup plan if rejected (phased purchase)

### Post-Submission Checklist
- [ ] Got acknowledgment receipt (stamped & dated)
- [ ] Noted expected review timeline
- [ ] Set calendar reminder for follow-up (Day 7, Day 14)
- [ ] Informed project guide about submission
- [ ] Started dataset collection anyway (doesn't require hardware!)

---

## Contact Information

**Student Details:**
- Name: Vedant
- Roll No: [Fill in]
- Department: [Fill in]
- Year: First Year (2026-29 batch)
- Email: [Fill in]
- Phone: [Fill in]

**Project Guide:**
- Name: [Fill in]
- Department: [Fill in]
- Email: [Fill in]
- Phone: [Fill in]

**Innovation Cell (PCCOE):**
- Office: [Check college website]
- Email: [Check college website - likely innovation@pccoepune.org]
- Phone: [Check college website]
- Visit Hours: [Typically 11 AM - 4 PM on weekdays]

---

## Conclusion

This project represents a unique opportunity for PCCOE to contribute to 
sustainable technology development while nurturing student innovation. 
The requested funding of ₹10,650 is a minimal investment with significant 
returns in publications, competitions, and institutional reputation.

I am committed to delivering all promised outcomes and representing PCCOE 
at national platforms. With your support, I am confident of producing 
impactful research that addresses a critical societal challenge.

Thank you for considering this application. I look forward to a positive 
response and the opportunity to make PCCOE proud.

---

**Prepared by:** Vedant  
**Date:** September 15, 2026  
**Version:** 1.0  

---

## Appendix: Quick Reference

### Elevator Pitch (30 seconds)
*"I'm developing an AI system that automatically identifies plastic types 
using a camera and YOLO deep learning. It runs on a Raspberry Pi - a 
small computer - and can classify PET, HDPE, and other plastics in 
real-time. This Year 1 focuses on training the model; Years 2-3 will 
integrate it into a smart bin. I need ₹10,650 for hardware. In return, 
PCCOE gets a research paper, competition participation, and a working 
prototype. It's cost-effective, impactful, and aligned with Swachh 
Bharat Mission."*

### Key Numbers to Remember
- **Budget:** ₹10,650
- **Timeline:** 12 months (Aug 2026 - July 2027)
- **Target Accuracy:** >85% mAP@0.5
- **Dataset Size:** 2000+ images
- **ROI Ratio:** 12:1 (conservative estimate)
- **Expected FPS:** 8-12 on Raspberry Pi 4

### Alignment with National/Institutional Goals
✅ Swachh Bharat Mission 2.0  
✅ Smart India Hackathon 2026  
✅ Digital India Initiative  
✅ UN SDG 11, 12, 13  
✅ AICTE Innovation Guidelines  
✅ PCCOE Vision for Research Excellence  

---

**Good luck with your funding application! 🚀**
