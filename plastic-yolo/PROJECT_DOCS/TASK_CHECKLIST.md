# ✅ TASK CHECKLIST - Data Collection
**Date:** September 15, 2026  
**Time to Complete:** 2-3 hours  
**Status:** Ready to start when you have time

---

## 📋 YOUR TASKS (In Order)

### **TASK 1: Find Plastic Items (10 minutes)**

Go around your home and collect:
- [ ] 5-10 PET bottles (water bottles, soda bottles, juice bottles)
- [ ] 5-10 HDPE containers (shampoo bottles, detergent bottles, milk jugs)
- [ ] 5-10 Other plastics (food containers, plastic bags, yogurt cups)

**Place them all on a table with good lighting**

---

### **TASK 2: Take Photos (30-60 minutes)**

**For EACH item, take 3-5 photos from different angles:**

1. [ ] **Top view** - Camera looking straight down
2. [ ] **Side view** - Horizontal angle
3. [ ] **45-degree angle** - Diagonal view
4. [ ] **Close-up** - Label/texture details
5. [ ] **Group shot** - 2-3 items together

**Photography Tips:**
- ✅ Use good lighting (near window or bright room)
- ✅ Keep focus clear (tap to focus on phone)
- ✅ Plain background (white paper, table, or floor)
- ✅ Make item fill 60-80% of the frame

**TARGET: 50-100 photos total**

---

### **TASK 3: Transfer Photos to Laptop (15 minutes)**

**Steps:**
1. [ ] Connect phone to laptop via USB cable
2. [ ] Open phone storage on laptop
3. [ ] Find your photos (usually in DCIM/Camera folder)
4. [ ] Copy all plastic photos to laptop

**Save them here:**
```
📁 C:\Users\LOQ\Desktop\Claude code\plastic-waste-detection\data\raw\

Inside, create 3 folders if needed:
- PET/     ← Save PET bottle photos here
- HDPE/    ← Save HDPE container photos here
- Other/   ← Save other plastic photos here
```

---

### **TASK 4: Organize & Rename (15 minutes)**

**For each folder, rename files:**

- PET folder: 
  - `PET_001.jpg`
  - `PET_002.jpg`
  - `PET_003.jpg`
  - etc.

- HDPE folder:
  - `HDPE_001.jpg`
  - `HDPE_002.jpg`
  - etc.

- Other folder:
  - `Other_001.jpg`
  - `Other_002.jpg`
  - etc.

**Windows tip:** Right-click → Rename, type new name, it will auto-number!

---

### **TASK 5: Check Your Progress (2 minutes)**

**Open PowerShell and run:**
```bash
cd "C:\Users\LOQ\Desktop\Claude code\plastic-waste-detection"
python check_dataset.py
```

**This will show you:**
- How many images in each category
- Total images collected
- Progress toward Week 1 target (200 images)

---

## 🎯 SUCCESS CRITERIA

By the end, you should have:
- ✅ 50-100 photos total
- ✅ Photos organized in PET/HDPE/Other folders
- ✅ Files renamed properly
- ✅ Ready for next step (labeling in Roboflow)

---

## 📞 WHEN YOU'RE DONE

**Come back and tell me:**
"Done! Uploaded X photos"

**Then I'll help you with:**
1. Setting up Roboflow account
2. Labeling the images (drawing bounding boxes)
3. Training your first YOLO model!

---

## 💡 BONUS TIPS

### If You Want More Images:
- Ask family members for plastic items
- Check recycling bins (with permission)
- Take photos at college campus bins
- Visit local grocery store recycling area

### Photography Mistakes to Avoid:
- ❌ Too dark (bad lighting)
- ❌ Blurry (phone moved while taking photo)
- ❌ Too far away (item too small in frame)
- ❌ Cluttered background (hard to see the item)

### Good Example:
```
✅ Bright lighting
✅ Clear focus
✅ Plain background
✅ Item fills most of frame
✅ Multiple angles
```

---

## ⏰ ESTIMATED TIME

- **Fast:** 1.5 hours (if you rush)
- **Normal:** 2-3 hours (recommended)
- **Thorough:** 4-5 hours (if collecting 150+ photos)

**Don't rush!** Quality > Quantity

Better to have 50 good photos than 100 bad ones.

---

## 📂 FOLDER STRUCTURE (Reference)

After you're done, it should look like this:

```
plastic-waste-detection/
└── data/
    └── raw/
        ├── PET/
        │   ├── PET_001.jpg
        │   ├── PET_002.jpg
        │   ├── PET_003.jpg
        │   └── ... (15-30 more)
        ├── HDPE/
        │   ├── HDPE_001.jpg
        │   ├── HDPE_002.jpg
        │   ├── HDPE_003.jpg
        │   └── ... (15-30 more)
        └── Other/
            ├── Other_001.jpg
            ├── Other_002.jpg
            ├── Other_003.jpg
            └── ... (15-30 more)
```

---

## 🚨 COMMON ISSUES & SOLUTIONS

### Issue 1: "Can't find the folder"
**Solution:** 
```bash
# Run this to open the folder directly:
explorer "C:\Users\LOQ\Desktop\Claude code\plastic-waste-detection\data\raw"
```

### Issue 2: "Phone won't connect to laptop"
**Solution:**
- Try a different USB cable
- Enable "File Transfer" mode on phone (not just charging)
- Or use Google Photos / cloud transfer

### Issue 3: "Don't have enough plastic items"
**Solution:**
- Start with what you have (even 20-30 photos is good!)
- Collect more over next 2-3 days
- Use different angles of same items (counts as different data)

### Issue 4: "Photos are too large (10-20 MB each)"
**Solution:**
- It's okay! We'll resize them later
- Or use phone's "Medium quality" setting (saves space)

---

## 📅 DEADLINES

- **Today (Sept 15):** Collect 50-100 photos ⏰ **[DO THIS WHEN YOU HAVE TIME]**
- **Tomorrow (Sept 16):** Collect 50-100 more (total 100-200)
- **Sept 17-18:** Label images in Roboflow
- **Sept 19:** Train first model!

---

## ✅ QUICK CHECKLIST (Copy This)

```
DATA COLLECTION CHECKLIST:
─────────────────────────────
[ ] Found 15-30 plastic items at home
[ ] Set up photography area (good lighting)
[ ] Took 50-100 photos from multiple angles
[ ] Connected phone to laptop
[ ] Copied photos to laptop
[ ] Organized into PET/HDPE/Other folders
[ ] Renamed files (PET_001.jpg, etc.)
[ ] Ran check_dataset.py to verify
[ ] Total images: _____ (target: 50+)
─────────────────────────────
Status: Ready for labeling! ✅
```

---

## 🎯 WHAT'S NEXT (After Collection)

Once you upload photos and tell me "Done!", we'll move to:

### **STEP 2: Image Labeling**
- Create Roboflow account (free)
- Upload your images
- Draw bounding boxes around objects
- Export in YOLO format

### **STEP 3: First Training**
- Train YOLOv8n on your dataset
- See your model detect plastic types!
- Evaluate accuracy

---

## 💬 WHEN YOU'RE BACK

Just say:
- "Done! Uploaded 50 photos" 
- or "Need help with [specific issue]"
- or "Ready for next step"

And I'll guide you immediately! 🚀

---

**Created:** Sept 15, 2026, 2:07 PM  
**Status:** ⏳ Waiting for you to collect photos  
**Next:** Come back when done, we'll label images together!

---

**Good luck with collection! Take your time and get good quality photos! 📸**
