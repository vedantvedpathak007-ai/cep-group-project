# Purchase Timeline & Priority Guide
## Cost-Effective Setup (₹10,650 Total Budget)

**Project:** Plastic Waste Detection System  
**Budget:** ₹10,650  
**Timeline:** 4 Weeks (September-October 2026)  
**Target:** Fully functional YOLO-based detection system

---

## 📅 Week-by-Week Purchase Plan

### **Week 1 (Sept 15-21, 2026) - Core Components** 
**Priority:** 🔴 CRITICAL - Cannot proceed without these

| Item | Specification | Vendor | Price | Purpose |
|------|--------------|--------|-------|---------|
| **Raspberry Pi 4** | 4GB RAM Model B | robu.in / amazon.in | ₹5,500 | Main processing unit |
| **MicroSD Card** | SanDisk 64GB Class 10 U1 | Amazon | ₹600 | OS + Model storage |
| **Power Supply** | Official 5V 3A USB-C | robu.in | ₹800 | Stable power delivery |

**Week 1 Subtotal:** ₹6,900

**Where to Buy:**
- 🛒 **robu.in:** [Raspberry Pi 4 Starter Bundle](https://robu.in/product/raspberry-pi-4-model-b-4gb-ram/) - Often includes SD card
- 🛒 **Amazon:** Search "Raspberry Pi 4 4GB Official"
- 🛒 **thingbits.in:** Alternative vendor

**Action Items:**
- [ ] Compare prices across 3 vendors
- [ ] Check for bundle deals (Pi + SD + Power)
- [ ] Verify seller ratings (4.5+ stars)
- [ ] Place order by Sept 17 for delivery by Sept 20

**Setup This Week:**
- Install Raspberry Pi OS
- Update system packages
- Install Python 3.9+
- Test basic functionality

---

### **Week 2 (Sept 22-28, 2026) - Vision System**
**Priority:** 🟠 HIGH - Required for detection

| Item | Specification | Vendor | Price | Purpose |
|------|--------------|--------|-------|---------|
| **USB Webcam** | Logitech C270 HD (720p) | Amazon / Flipkart | ₹1,800 | Vision input |
| **USB Extension Cable** | 1.5m USB 2.0 A Male to Female | Local shop | ₹50 | Flexible camera positioning |

**Week 2 Subtotal:** ₹1,850

**Where to Buy:**
- 🛒 **Amazon:** "Logitech C270 HD Webcam"
- 🛒 **Flipkart:** Often has better webcam deals
- 🛒 **Local:** FC Road Electronics (Pune) for cables

**Alternative Options (Same Budget):**
- Microsoft LifeCam HD-3000 (₹1,900)
- Generic 1080p USB Webcam (₹1,200-1,500) - Check reviews!

**Action Items:**
- [ ] Order webcam by Sept 23
- [ ] Test webcam with `v4l2-ctl --list-devices`
- [ ] Install OpenCV: `pip install opencv-python`
- [ ] Run test capture script

**Setup This Week:**
```bash
# Test webcam
python -c "import cv2; cap = cv2.VideoCapture(0); ret, frame = cap.read(); print('Webcam OK' if ret else 'Failed')"
```

---

### **Week 3 (Sept 29 - Oct 5, 2026) - Peripherals & Setup**
**Priority:** 🟡 MEDIUM - Needed for initial setup only

| Item | Specification | Vendor | Price | Purpose |
|------|--------------|--------|-------|---------|
| **USB Keyboard** | Basic wired keyboard | Local shop / Amazon | ₹300 | Initial setup |
| **USB Mouse** | Basic optical mouse | Local shop / Amazon | ₹200 | Initial setup |
| **HDMI Cable** | 1.5m HDMI to HDMI | Local shop | ₹100 | Connect to monitor |

**Week 3 Subtotal:** ₹600

**💡 Cost-Saving Tip:**
- Borrow from home/friends for initial setup
- After setup, use SSH for remote access (no keyboard/mouse needed!)
- **Potential Savings:** ₹500

**Where to Buy:**
- 🏪 **Local Electronics Shop:** Cheaper than online for basics
- 🛒 **Amazon:** "USB Keyboard Mouse Combo" (₹400-500)

**Action Items:**
- [ ] Use existing HDMI cable if available
- [ ] Borrow keyboard/mouse if possible
- [ ] Set up SSH access for future remote work
- [ ] Configure VNC for remote desktop

**Setup This Week:**
- Enable SSH: `sudo systemctl enable ssh`
- Enable VNC: `sudo raspi-config` → Interface Options → VNC
- Get Pi's IP: `hostname -I`
- Test remote access from laptop

---

### **Week 4 (Oct 6-12, 2026) - Enclosure & Cooling**
**Priority:** 🟢 LOW-MEDIUM - Important for longevity

| Item | Specification | Vendor | Price | Purpose |
|------|--------------|--------|-------|---------|
| **Raspberry Pi Case** | Acrylic case with fan | robu.in | ₹300 | Protection + cooling |
| **Heat Sinks** | Set of 3 (aluminum) | robu.in | ₹150 | Passive cooling |
| **Cooling Fan** | 5V 30mm fan | robu.in | ₹150 | Active cooling |
| **Jumper Wires** | 40-pin M-F set | robu.in | ₹100 | Fan connection |
| **LED Indicators** | 2x LEDs (Red/Green) + Resistors | Local electronics | ₹50 | Status indication |
| **Miscellaneous** | Zip ties, screws, tape | Local hardware | ₹200 | Assembly |

**Week 4 Subtotal:** ₹950

**Where to Buy:**
- 🛒 **robu.in:** "Raspberry Pi 4 Case with Fan Kit" (₹400 - includes case + fan + heatsinks)
- 🏪 **Local Electronics:** FC Road (Pune) for small components

**DIY Alternative (Save ₹250):**
- Use cardboard box (free)
- Passive cooling only (heatsinks)
- **Revised Cost:** ₹700

**Action Items:**
- [ ] Order cooling kit by Oct 7
- [ ] 3D print custom case at college lab (optional)
- [ ] Assemble case and install fan
- [ ] Monitor temperatures: `vcgencmd measure_temp`

**Setup This Week:**
- Install components in case
- Connect fan to GPIO pins (5V + GND)
- Run stress test: `stress --cpu 4 --timeout 300s`
- Verify temp stays under 70°C

---

## 📊 Total Budget Breakdown

```
═══════════════════════════════════════════════════════════
Week 1: Core Components                           ₹6,900
Week 2: Vision System                             ₹1,850
Week 3: Peripherals                               ₹600
Week 4: Enclosure & Cooling                       ₹950
───────────────────────────────────────────────────────────
SUBTOTAL:                                         ₹10,300
Buffer for shipping/taxes/extras:                 ₹350
═══════════════════════════════════════════════════════════
GRAND TOTAL:                                      ₹10,650
═══════════════════════════════════════════════════════════
```

---

## 🎯 Priority Matrix

### Must Have (Cannot skip)
1. ✅ Raspberry Pi 4 (4GB)
2. ✅ MicroSD Card (64GB)
3. ✅ Power Supply (Official 5V 3A)
4. ✅ USB Webcam

**Subtotal:** ₹8,750

### Should Have (Recommended)
5. ⚠️ Cooling solution (heatsinks + fan)
6. ⚠️ Basic case for protection

**Subtotal:** +₹450

### Nice to Have (Can defer)
7. 💡 Keyboard/Mouse (borrow instead)
8. 💡 LED indicators
9. 💡 Extra cables/accessories

**Subtotal:** +₹350 (or skip and save)

---

## 💰 Cost Optimization Strategies

### Strategy 1: Borrow & Reuse (Save ₹600-800)
```
Borrow from home/friends:
- Keyboard & Mouse                    -₹500
- HDMI Cable                          -₹100
- Old USB power bank for testing      -₹0
───────────────────────────────────────────
NEW TOTAL:                            ₹9,850
```

### Strategy 2: DIY Cooling (Save ₹250)
```
Skip fancy case:
- Use cardboard box                   ₹0
- Keep heatsinks only                 ₹150
───────────────────────────────────────────
Savings on Week 4:                    ₹250
NEW TOTAL:                            ₹10,400
```

### Strategy 3: Bundle Deals (Save ₹500-800)
```
Look for starter kits:
- "Raspberry Pi 4 4GB Starter Kit"
  Usually includes: Pi + Case + SD + Power + Heatsinks
  Bundle Price: ₹6,500 (vs ₹7,350 separate)
───────────────────────────────────────────
Savings:                              ₹850
```

---

## 🛒 Recommended Vendors (India)

### Online (Verified Sellers)

#### 1. **robu.in** ⭐ Best for Raspberry Pi
- ✅ Authorized Raspberry Pi reseller
- ✅ Fast shipping (3-5 days)
- ✅ Bundle deals available
- 🔗 [https://robu.in](https://robu.in)

#### 2. **Amazon.in** ⭐ Best for Webcam
- ✅ Fast delivery (1-2 days Prime)
- ✅ Easy returns
- ✅ Competitive webcam pricing
- 🔗 Search: "Raspberry Pi 4 4GB" or "Logitech C270"

#### 3. **thingbits.in** ⭐ Alternative
- ✅ Good component selection
- ✅ Maker-friendly
- 🔗 [https://thingbits.in](https://thingbits.in)

#### 4. **Flipkart.in** ⭐ Sales & Deals
- ✅ Big Billion Days (October) - 15% off
- ✅ Good for webcams
- 🔗 Watch for festive sales!

### Local (Pune)

#### 1. **FC Road Electronics Market**
- 📍 Fergusson College Road, Pune
- 💡 Best for: Small components, cables, LEDs
- 💰 Negotiable prices

#### 2. **Lamington Road** (Mumbai - Day Trip)
- 📍 Mumbai Central
- 💡 Best for: Bulk buying, rare components
- 💰 Wholesale prices
- 🚆 2.5 hours from Pune by train

#### 3. **College Electronics Lab**
- 💡 Borrow: Keyboard, mouse, HDMI cable, multimeter
- 💡 Use: 3D printer for custom case

---

## 📦 Week 1 Detailed Action Plan

### Monday, Sept 15, 2026 (TODAY!)

**Morning (9 AM - 12 PM):**
1. [ ] Research bundle deals on robu.in
2. [ ] Compare prices:
   - robu.in vs amazon.in vs thingbits.in
3. [ ] Check reviews (min 4+ stars)
4. [ ] Take screenshot of best 3 options

**Afternoon (2 PM - 5 PM):**
1. [ ] Create comparison spreadsheet
2. [ ] Check delivery estimates (need by Sept 20)
3. [ ] Verify payment method (COD vs prepaid)
4. [ ] Get approval if using college funding

**Evening (6 PM - 8 PM):**
1. [ ] Finalize vendor selection
2. [ ] Add items to cart
3. [ ] Apply coupon codes (search "robu.in coupon" on Google)
4. [ ] Place order before 8 PM for next-day processing

---

### Tuesday, Sept 16, 2026

**Tasks:**
1. [ ] Confirm order status
2. [ ] Track shipment
3. [ ] Download Raspberry Pi Imager
4. [ ] Download Raspberry Pi OS (64-bit)
5. [ ] Read: [Raspberry Pi Getting Started Guide](https://www.raspberrypi.com/documentation/computers/getting-started.html)

---

### Wednesday-Thursday, Sept 17-18, 2026

**Prep Work (While waiting for delivery):**
1. [ ] Read project README.md
2. [ ] Review YOLO documentation
3. [ ] Install dependencies on your laptop:
   ```bash
   pip install ultralytics opencv-python torch
   ```
4. [ ] Download sample plastic waste images for testing
5. [ ] Set up GitHub repo (if not done)

---

### Friday, Sept 19, 2026

**Expected Delivery Day:**
1. [ ] Unbox and inspect all components
2. [ ] Take inventory (match against order)
3. [ ] Check for physical damage
4. [ ] Keep packaging for returns (if needed)

**First Setup:**
```bash
# 1. Flash Raspberry Pi OS to SD card (on laptop)
# 2. Enable SSH (create empty 'ssh' file in boot partition)
# 3. Insert SD card into Pi
# 4. Connect Pi to monitor, keyboard, mouse
# 5. Power on!
```

---

### Saturday-Sunday, Sept 20-21, 2026

**Weekend Setup Sprint:**

**Hour 1-2: Basic Setup**
- [ ] Complete Raspberry Pi OS first-boot setup
- [ ] Connect to Wi-Fi
- [ ] Update system:
  ```bash
  sudo apt update && sudo apt upgrade -y
  ```

**Hour 3-4: Development Environment**
- [ ] Install Python packages:
  ```bash
  pip3 install ultralytics opencv-python torch torchvision numpy
  ```
- [ ] Test imports:
  ```bash
  python3 -c "from ultralytics import YOLO; print('YOLO OK!')"
  ```

**Hour 5-6: Project Setup**
- [ ] Clone your project:
  ```bash
  git clone <your-repo-url>
  cd plastic-waste-detection
  pip3 install -r requirements.txt
  ```

**Hour 7-8: Validation**
- [ ] Run YOLO test:
  ```bash
  yolo predict model=yolov8n.pt source='https://ultralytics.com/images/bus.jpg'
  ```
- [ ] Verify detection works!

---

## 📋 Shopping Checklist (Print & Use)

```
WEEK 1: CORE COMPONENTS (₹6,900)
┌────────────────────────────────────────────────────────┐
│ [ ] Raspberry Pi 4 (4GB)                    ₹5,500    │
│ [ ] MicroSD Card 64GB                       ₹600      │
│ [ ] Official Power Supply 5V 3A             ₹800      │
│                                                        │
│ Vendor: _________________  Order #: ________          │
│ Delivery: Sept ___                                    │
└────────────────────────────────────────────────────────┘

WEEK 2: VISION (₹1,850)
┌────────────────────────────────────────────────────────┐
│ [ ] Logitech C270 Webcam                    ₹1,800    │
│ [ ] USB Extension Cable 1.5m                ₹50       │
│                                                        │
│ Vendor: _________________  Order #: ________          │
└────────────────────────────────────────────────────────┘

WEEK 3: PERIPHERALS (₹600) - Can borrow to save!
┌────────────────────────────────────────────────────────┐
│ [ ] USB Keyboard                            ₹300      │
│ [ ] USB Mouse                               ₹200      │
│ [ ] HDMI Cable                              ₹100      │
│                                                        │
│ Borrowed from: _________________  (Save ₹600!)       │
└────────────────────────────────────────────────────────┘

WEEK 4: COOLING (₹950)
┌────────────────────────────────────────────────────────┐
│ [ ] Pi Case with Fan                        ₹300      │
│ [ ] Heat Sinks (3-pack)                     ₹150      │
│ [ ] Cooling Fan 5V                          ₹150      │
│ [ ] Jumper Wires                            ₹100      │
│ [ ] LEDs + Resistors                        ₹50       │
│ [ ] Misc (zip ties, tape)                   ₹200      │
│                                                        │
│ Vendor: _________________                            │
└────────────────────────────────────────────────────────┘

                        TOTAL: ₹10,300
                        Buffer: ₹350
                        ═════════════════
                        GRAND TOTAL: ₹10,650
```

---

## 🚨 Common Mistakes to Avoid

### ❌ Don't Do This:
1. **Buying incompatible SD cards** - Must be Class 10, 32GB minimum
2. **Using cheap phone chargers** - Pi needs stable 3A supply
3. **Skipping cooling** - Pi 4 gets hot during YOLO inference (70-85°C!)
4. **Buying HDMI to HDMI-mini** - Pi 4 uses micro-HDMI (check cable type!)
5. **Ordering from unverified sellers** - Risk of counterfeit products

### ✅ Do This Instead:
1. Buy official/branded SD cards (SanDisk, Samsung)
2. Use official Raspberry Pi power supply
3. Add heatsinks minimum (fan recommended)
4. Buy "HDMI to micro-HDMI" or use adapter
5. Check seller ratings (4.5+ stars, 1000+ reviews)

---

## 📞 Support & Resources

### If You Get Stuck:

**Hardware Issues:**
- 📧 robu.in support: support@robu.in
- 💬 Raspberry Pi Forums: [raspberrypi.org/forums](https://forums.raspberrypi.com/)

**Software Issues:**
- 📖 Ultralytics Docs: [docs.ultralytics.com](https://docs.ultralytics.com/)
- 💬 Ultralytics Discord: [discord.gg/ultralytics](https://discord.gg/ultralytics)

**College Resources:**
- 🏫 PCCOE Electronics Lab
- 👨‍🏫 Project Guide
- 👥 Senior students who used Raspberry Pi

---

## 🎓 Funding Application Template

If applying for college funding, use this:

```
Subject: Hardware Funding Request - Plastic Waste Detection (SIH 2026)

Dear [Innovation Cell / HOD],

I am requesting funding for hardware components for my Year 1 capstone 
project: "AI-Based Plastic Waste Detection using YOLO."

Total Amount: ₹10,650

Breakdown:
- Raspberry Pi 4 (4GB) computing platform: ₹6,900
- USB Webcam for vision input: ₹1,850  
- Cooling & enclosure for longevity: ₹950
- Basic peripherals: ₹600
- Miscellaneous: ₹350

This project aligns with:
- Smart India Hackathon 2026 problem statement
- Swachh Bharat Mission objectives
- AICTE Innovation guidelines

Expected Outcomes:
- Research paper (target: IEEE conference)
- Working prototype by Dec 2026
- Foundation for Years 2-3 AIoT integration

ROI for College:
- Competition participation (SIH, hackathons)
- Publication with college affiliation
- Demo for campus waste management

Attached: Detailed hardware list, project timeline, vendor quotations

Thank you for your consideration.

Regards,
Vedant
[Roll No] | [Department] | [Contact]
```

---

## 📈 Success Metrics

### End of Week 1:
✅ Raspberry Pi purchased and delivered  
✅ OS installed and booting  
✅ Internet connectivity verified

### End of Week 2:
✅ Webcam connected and working  
✅ OpenCV capturing frames  
✅ YOLO inference working (test model)

### End of Week 3:
✅ SSH access configured  
✅ Development environment complete  
✅ Project code running on Pi

### End of Week 4:
✅ Hardware fully assembled  
✅ Cooling solution working (temp <70°C)  
✅ Ready for dataset preparation!

---

## 🎯 Next Steps After Purchase

Once you have all hardware (by Oct 12):

1. **Week 5-8:** Dataset Collection
   - Collect 500+ plastic waste images
   - Label using Roboflow
   - Split train/val/test (70/20/10)

2. **Week 9-12:** Baseline Training
   - Train YOLOv8n on your dataset
   - Evaluate performance
   - Document results

3. **Month 4-6:** Optimization
   - Error analysis
   - Data augmentation
   - Hyperparameter tuning

---

**Created:** September 15, 2026  
**For:** PCCOE Capstone Project  
**Student:** Vedant  
**Budget:** ₹10,650 (Cost-Effective Option)

**Questions?** Refer to HARDWARE_LIST.md for component details.

---

🚀 **Ready to start? Begin with Week 1 action plan above!**
