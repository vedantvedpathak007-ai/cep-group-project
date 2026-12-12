# 🎯 HUMANITY BADGE - PROTOTYPE IMPLEMENTATION PLAN

## Project: "Is This Human?" - Keystroke & Mouse Dynamics Bot Detection
**Team:** Pushkar Dhoot, Parth Popli, Vedant Sarda, Vedant Vedpatak (VIT)  
**Hackathon:** SIH 2026 (National Level)  
**Timeline:** 24-36 hours for working prototype

---

## 📊 WHAT YOU'RE BUILDING

### Core Concept:
A Chrome extension that detects bots vs humans by analyzing:
1. **Keystroke Dynamics:**
   - Key hold time (how long a key is pressed)
   - Flight time (time between key presses)
   - Typing rhythm patterns

2. **Mouse Dynamics:**
   - Mouse movement speed
   - Mouse jitter (micro-movements)
   - Click patterns

### How It Works (5 Steps):
```
1. TRIGGER → High-risk action (login, payment, form submit)
2. CAPTURE → User types a challenge phrase (e.g., "I am human")
3. EXTRACT → Record keystroke & mouse behavioral features
4. SCORE → ML model (Isolation Forest) scores humanity (0-100%)
5. DECISION → Score ≥70% = Human ✅ | Score <70% = Bot ❌
```

---

## 🛠️ TECHNICAL STACK

### Frontend:
- HTML5, CSS3, JavaScript (ES6+)
- Chrome Extension APIs (manifest v3)
- Real-time event listeners (keydown, keyup, mousemove)

### ML Framework:
- **TensorFlow.js** (runs in browser, no backend needed!)
- **Algorithm:** Isolation Forest (anomaly detection)
- **Model Size:** <2MB (lightweight)

### Data Storage:
- Chrome Local Storage (for user baseline)
- IndexedDB (for audit logs)

### Deployment:
- Chrome Web Store (extension)
- GitHub Pages (demo website)

---

## 📁 PROJECT STRUCTURE

```
humanity-badge/
├── extension/                  # Chrome Extension
│   ├── manifest.json          # Extension config
│   ├── popup/
│   │   ├── popup.html         # Extension popup UI
│   │   ├── popup.js           # Popup logic
│   │   └── popup.css          # Styling
│   ├── background/
│   │   └── background.js      # Background service worker
│   ├── content/
│   │   └── content.js         # Injected into web pages
│   ├── ml/
│   │   ├── model.js           # TensorFlow.js model
│   │   ├── feature_extractor.js  # Extract keystroke/mouse features
│   │   └── isolation_forest.js   # Anomaly detection logic
│   ├── assets/
│   │   ├── icon16.png
│   │   ├── icon48.png
│   │   └── icon128.png
│   └── utils/
│       ├── logger.js          # SHA-256 audit logs
│       └── storage.js         # Chrome storage wrapper
├── demo-website/              # Demo landing page
│   ├── index.html
│   ├── demo.js
│   └── style.css
├── training/                  # ML model training scripts
│   ├── collect_data.py        # Collect training data
│   ├── train_model.py         # Train Isolation Forest
│   ├── convert_to_tfjs.py     # Convert to TensorFlow.js
│   └── data/
│       ├── human_data.csv     # Real human keystroke data
│       └── bot_data.csv       # Synthetic bot data
├── tests/
│   ├── test_extension.js
│   └── test_model.js
├── README.md
└── package.json
```

---

## 🚀 IMPLEMENTATION PLAN (24-36 Hours)

### **PHASE 1: Setup & Data Collection (6 hours)**

#### Hour 1-2: Project Setup
```bash
# Create project folder
mkdir humanity-badge
cd humanity-badge

# Initialize
npm init -y

# Install dependencies
npm install tensorflow @tensorflow/tfjs-node
npm install crypto-js  # For SHA-256 hashing
```

#### Hour 3-4: Build Data Collection Tool
**File:** `training/collect_data.html`

```html
<!DOCTYPE html>
<html>
<head>
    <title>Data Collection - Humanity Badge</title>
</head>
<body>
    <h1>Training Data Collection</h1>
    <p>Type this phrase: <strong>"The quick brown fox jumps"</strong></p>
    <input type="text" id="typing-input" placeholder="Start typing..." />
    
    <div id="mouse-area" style="width:500px; height:300px; border:1px solid black;">
        Move your mouse here naturally
    </div>
    
    <button onclick="downloadData()">Download My Data</button>
    
    <script src="collect_data.js"></script>
</body>
</html>
```

**File:** `training/collect_data.js`

```javascript
let keystrokeData = [];
let mouseData = [];
let lastKeyTime = null;

// Capture keystroke dynamics
document.getElementById('typing-input').addEventListener('keydown', (e) => {
    const now = Date.now();
    
    keystrokeData.push({
        key: e.key,
        keyCode: e.keyCode,
        timestamp: now,
        holdTime: null,  // Will be filled on keyup
        flightTime: lastKeyTime ? now - lastKeyTime : 0
    });
    
    lastKeyTime = now;
});

document.getElementById('typing-input').addEventListener('keyup', (e) => {
    const now = Date.now();
    
    // Find corresponding keydown
    const downEvent = keystrokeData.find(k => 
        k.key === e.key && k.holdTime === null
    );
    
    if (downEvent) {
        downEvent.holdTime = now - downEvent.timestamp;
    }
});

// Capture mouse dynamics
let lastMouseTime = Date.now();
let lastMouseX = 0;
let lastMouseY = 0;

document.getElementById('mouse-area').addEventListener('mousemove', (e) => {
    const now = Date.now();
    const timeDiff = now - lastMouseTime;
    
    if (timeDiff > 10) {  // Sample every 10ms to avoid overload
        const dx = e.clientX - lastMouseX;
        const dy = e.clientY - lastMouseY;
        const distance = Math.sqrt(dx*dx + dy*dy);
        const speed = distance / timeDiff;
        
        mouseData.push({
            x: e.clientX,
            y: e.clientY,
            timestamp: now,
            speed: speed,
            jitter: Math.abs(dx) + Math.abs(dy)  // Simplified jitter
        });
        
        lastMouseTime = now;
        lastMouseX = e.clientX;
        lastMouseY = e.clientY;
    }
});

// Download collected data
function downloadData() {
    const data = {
        keystroke: keystrokeData,
        mouse: mouseData,
        label: 'human',  // Mark as human data
        timestamp: new Date().toISOString()
    };
    
    const blob = new Blob([JSON.stringify(data, null, 2)], 
        {type: 'application/json'});
    const url = URL.createObjectURL(blob);
    
    const a = document.createElement('a');
    a.href = url;
    a.download = `human_data_${Date.now()}.json`;
    a.click();
}
```

**Action:** Collect data from 10-20 people (teammates, friends) → Get 50+ samples

---

### **PHASE 2: ML Model Development (8 hours)**

#### Hour 5-8: Feature Extraction

**File:** `extension/ml/feature_extractor.js`

```javascript
/**
 * Extract 12 behavioral features from keystroke & mouse data
 */
class FeatureExtractor {
    extractKeystrokeFeatures(keystrokeData) {
        // Filter out incomplete data
        const validKeys = keystrokeData.filter(k => k.holdTime !== null);
        
        if (validKeys.length < 5) {
            return null;  // Not enough data
        }
        
        // Feature 1-4: Keystroke timing statistics
        const holdTimes = validKeys.map(k => k.holdTime);
        const flightTimes = validKeys.map(k => k.flightTime).filter(f => f > 0);
        
        return {
            avgHoldTime: this.mean(holdTimes),
            stdHoldTime: this.std(holdTimes),
            avgFlightTime: this.mean(flightTimes),
            stdFlightTime: this.std(flightTimes),
        };
    }
    
    extractMouseFeatures(mouseData) {
        if (mouseData.length < 10) {
            return null;
        }
        
        const speeds = mouseData.map(m => m.speed);
        const jitters = mouseData.map(m => m.jitter);
        
        // Feature 5-8: Mouse dynamics
        return {
            avgSpeed: this.mean(speeds),
            stdSpeed: this.std(speeds),
            avgJitter: this.mean(jitters),
            stdJitter: this.std(jitters),
        };
    }
    
    extractCombinedFeatures(keystrokeData, mouseData) {
        const kFeatures = this.extractKeystrokeFeatures(keystrokeData);
        const mFeatures = this.extractMouseFeatures(mouseData);
        
        if (!kFeatures || !mFeatures) {
            return null;
        }
        
        // Combine into 12D feature vector
        return [
            kFeatures.avgHoldTime,
            kFeatures.stdHoldTime,
            kFeatures.avgFlightTime,
            kFeatures.stdFlightTime,
            mFeatures.avgSpeed,
            mFeatures.stdSpeed,
            mFeatures.avgJitter,
            mFeatures.stdJitter,
            // Additional features:
            keystrokeData.length / (keystrokeData[keystrokeData.length-1].timestamp - keystrokeData[0].timestamp) * 1000,  // Keys per second
            this.calculateRhythmConsistency(keystrokeData),  // Typing rhythm
            this.calculateMouseSmoothness(mouseData),  // Mouse smoothness
            this.calculatePauseCount(keystrokeData)  // Number of pauses
        ];
    }
    
    // Helper functions
    mean(arr) {
        return arr.reduce((a,b) => a+b, 0) / arr.length;
    }
    
    std(arr) {
        const avg = this.mean(arr);
        const squareDiffs = arr.map(x => Math.pow(x - avg, 2));
        return Math.sqrt(this.mean(squareDiffs));
    }
    
    calculateRhythmConsistency(keystrokeData) {
        const intervals = [];
        for (let i = 1; i < keystrokeData.length; i++) {
            intervals.push(keystrokeData[i].timestamp - keystrokeData[i-1].timestamp);
        }
        return this.std(intervals) / this.mean(intervals);  // Coefficient of variation
    }
    
    calculateMouseSmoothness(mouseData) {
        // Calculate how smooth the mouse movement is (low = smooth, high = jerky)
        let totalChange = 0;
        for (let i = 1; i < mouseData.length; i++) {
            const speedDiff = Math.abs(mouseData[i].speed - mouseData[i-1].speed);
            totalChange += speedDiff;
        }
        return totalChange / mouseData.length;
    }
    
    calculatePauseCount(keystrokeData) {
        // Count pauses (gaps > 500ms between keystrokes)
        let pauseCount = 0;
        for (let i = 1; i < keystrokeData.length; i++) {
            if (keystrokeData[i].flightTime > 500) {
                pauseCount++;
            }
        }
        return pauseCount;
    }
}

// Export for use in extension
if (typeof module !== 'undefined') {
    module.exports = FeatureExtractor;
}
```

#### Hour 9-12: Train Isolation Forest Model

**File:** `training/train_model.py`

```python
import numpy as np
import json
from sklearn.ensemble import IsolationForest
import tensorflowjs as tfjs
import tensorflow as tf

# Load collected human data
human_data = []
for i in range(1, 51):  # 50 human samples
    try:
        with open(f'data/human_data_{i}.json', 'r') as f:
            human_data.append(json.load(f))
    except:
        pass

# Extract features from human data
# (Use the same feature extraction logic as JavaScript)

# Create synthetic bot data (for training)
# Bots have:
# - Very consistent timing (low variance)
# - Unnaturally fast/slow typing
# - No mouse jitter
bot_data = []
for _ in range(50):
    bot_features = [
        np.random.uniform(50, 70),   # Very consistent hold time
        np.random.uniform(1, 5),     # Low variance (bots are consistent!)
        np.random.uniform(80, 100),  # Fast flight time
        np.random.uniform(1, 5),     # Low variance
        np.random.uniform(500, 1000), # Fast mouse speed
        np.random.uniform(1, 10),    # Low variance
        np.random.uniform(1, 5),     # Almost no jitter (bots move smoothly)
        np.random.uniform(1, 3),
        np.random.uniform(8, 12),    # Consistent typing speed
        np.random.uniform(0.1, 0.3), # Perfect rhythm
        np.random.uniform(0, 5),     # Smooth mouse
        np.random.uniform(0, 1)      # No pauses
    ]
    bot_data.append(bot_features)

# Combine data
X_human = np.array([extract_features(d) for d in human_data])
X_bot = np.array(bot_data)
X_all = np.vstack([X_human, X_bot])
y_all = np.array([1]*len(X_human) + [-1]*len(X_bot))  # 1=human, -1=bot

# Train Isolation Forest
model = IsolationForest(
    contamination=0.1,  # Expect 10% anomalies (bots)
    random_state=42
)
model.fit(X_all)

# Test accuracy
predictions = model.predict(X_all)
accuracy = np.sum(predictions == y_all) / len(y_all)
print(f"Training Accuracy: {accuracy*100:.2f}%")

# Convert to TensorFlow.js format
# (Isolation Forest doesn't natively support TFJS, so we'll use a simpler approach)
# Alternative: Use a Neural Network trained to mimic Isolation Forest decisions

# Save model parameters
import pickle
with open('isolation_forest_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved!")
```

**Note:** Since Isolation Forest doesn't directly export to TensorFlow.js, we'll use a simplified approach in the browser.

---

### **PHASE 3: Chrome Extension Development (10 hours)**

#### Hour 13-16: Extension Manifest & Structure

**File:** `extension/manifest.json`

```json
{
  "manifest_version": 3,
  "name": "Humanity Badge",
  "version": "1.0.0",
  "description": "Detect AI bots using keystroke & mouse dynamics",
  "permissions": [
    "storage",
    "activeTab"
  ],
  "background": {
    "service_worker": "background/background.js"
  },
  "content_scripts": [
    {
      "matches": ["<all_urls>"],
      "js": ["content/content.js"],
      "run_at": "document_idle"
    }
  ],
  "action": {
    "default_popup": "popup/popup.html",
    "default_icon": {
      "16": "assets/icon16.png",
      "48": "assets/icon48.png",
      "128": "assets/icon128.png"
    }
  },
  "icons": {
    "16": "assets/icon16.png",
    "48": "assets/icon48.png",
    "128": "assets/icon128.png"
  }
}
```

#### Hour 17-20: Content Script (Inject into Pages)

**File:** `extension/content/content.js`

```javascript
// This script runs on every webpage
console.log('🤖 Humanity Badge loaded');

// Detect high-risk actions
document.addEventListener('submit', (e) => {
    // Check if form is a login/payment form
    const form = e.target;
    const isHighRisk = form.action.includes('login') || 
                       form.action.includes('payment') ||
                       form.action.includes('transfer');
    
    if (isHighRisk) {
        e.preventDefault();  // Stop form submission
        showHumanityChallenge(form);
    }
});

function showHumanityChallenge(form) {
    // Create overlay
    const overlay = document.createElement('div');
    overlay.id = 'humanity-badge-overlay';
    overlay.innerHTML = `
        <div class="humanity-modal">
            <h2>🤖 Humanity Verification</h2>
            <p>Type this phrase to continue:</p>
            <p class="challenge-text">"I am a real human being"</p>
            <input type="text" id="humanity-input" placeholder="Start typing..." />
            <div id="mouse-area">Move your mouse here</div>
            <div id="status"></div>
        </div>
    `;
    document.body.appendChild(overlay);
    
    // Start capturing
    startCapture(form);
}

function startCapture(form) {
    const keystrokeData = [];
    const mouseData = [];
    let lastKeyTime = Date.now();
    
    const input = document.getElementById('humanity-input');
    const mouseArea = document.getElementById('mouse-area');
    
    // Keystroke capture
    input.addEventListener('keydown', (e) => {
        const now = Date.now();
        keystrokeData.push({
            key: e.key,
            timestamp: now,
            holdTime: null,
            flightTime: now - lastKeyTime
        });
        lastKeyTime = now;
    });
    
    input.addEventListener('keyup', (e) => {
        const now = Date.now();
        const downEvent = keystrokeData.find(k => 
            k.key === e.key && k.holdTime === null
        );
        if (downEvent) {
            downEvent.holdTime = now - downEvent.timestamp;
        }
    });
    
    // Mouse capture
    mouseArea.addEventListener('mousemove', (e) => {
        mouseData.push({
            x: e.clientX,
            y: e.clientY,
            timestamp: Date.now()
        });
    });
    
    // When user finishes typing
    input.addEventListener('input', (e) => {
        if (e.target.value.toLowerCase().includes('real human being')) {
            // Enough data collected, analyze!
            analyzeAndDecide(keystrokeData, mouseData, form);
        }
    });
}

async function analyzeAndDecide(keystrokeData, mouseData, form) {
    document.getElementById('status').textContent = '⏳ Analyzing...';
    
    // Send to background script for ML analysis
    chrome.runtime.sendMessage({
        action: 'analyze',
        data: { keystrokeData, mouseData }
    }, (response) => {
        if (response.score >= 70) {
            // Human detected!
            document.getElementById('status').textContent = 
                `✅ Verified! Humanity Score: ${response.score}%`;
            
            setTimeout(() => {
                document.getElementById('humanity-badge-overlay').remove();
                form.submit();  // Continue with original action
            }, 1000);
        } else {
            // Bot detected!
            document.getElementById('status').textContent = 
                `❌ Bot Detected! Score: ${response.score}%`;
            
            // Log security alert
            console.error('🚨 SECURITY ALERT: Bot detected!');
        }
    });
}
```

#### Hour 21-22: Background Script (ML Processing)

**File:** `extension/background/background.js`

```javascript
// Import ML logic
importScripts('../ml/feature_extractor.js');
importScripts('../ml/isolation_forest.js');

const featureExtractor = new FeatureExtractor();

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.action === 'analyze') {
        const { keystrokeData, mouseData } = request.data;
        
        // Extract features
        const features = featureExtractor.extractCombinedFeatures(
            keystrokeData, 
            mouseData
        );
        
        if (!features) {
            sendResponse({ score: 0, error: 'Insufficient data' });
            return;
        }
        
        // Score with Isolation Forest
        const score = scoreFeatures(features);
        
        // Log audit trail
        logAudit(features, score);
        
        sendResponse({ score: Math.round(score) });
    }
    
    return true;  // Keep channel open for async response
});

function scoreFeatures(features) {
    // Simplified Isolation Forest scoring
    // In production, this would use the trained model
    
    // Check for bot patterns:
    let botScore = 0;
    
    // Too consistent = bot (low variance)
    if (features[1] < 5 && features[3] < 5) {
        botScore += 30;  // Very consistent timing
    }
    
    // Too perfect rhythm = bot
    if (features[9] < 0.2) {
        botScore += 20;
    }
    
    // No mouse jitter = bot
    if (features[6] < 3) {
        botScore += 25;
    }
    
    // Unrealistic speed
    if (features[8] > 15 || features[8] < 2) {
        botScore += 25;
    }
    
    // Convert to humanity score (invert)
    const humanityScore = 100 - botScore;
    return Math.max(0, Math.min(100, humanityScore));
}

function logAudit(features, score) {
    // SHA-256 hash for forensic audit
    const crypto = require('crypto');
    const hash = crypto.createHash('sha256')
        .update(JSON.stringify(features))
        .digest('hex');
    
    const auditEntry = {
        timestamp: new Date().toISOString(),
        featureHash: hash,
        humanityScore: score,
        decision: score >= 70 ? 'APPROVED' : 'BLOCKED'
    };
    
    // Store in Chrome storage
    chrome.storage.local.get(['auditLog'], (result) => {
        const log = result.auditLog || [];
        log.push(auditEntry);
        chrome.storage.local.set({ auditLog: log });
    });
}
```

---

### **PHASE 4: Testing & Demo (6 hours)**

#### Hour 23-24: Build Demo Website

**File:** `demo-website/index.html`

```html
<!DOCTYPE html>
<html>
<head>
    <title>Humanity Badge - Live Demo</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            max-width: 800px;
            margin: 50px auto;
            padding: 20px;
        }
        .demo-form {
            border: 2px solid #333;
            padding: 30px;
            border-radius: 10px;
        }
        input {
            width: 100%;
            padding: 10px;
            margin: 10px 0;
            font-size: 16px;
        }
        button {
            background: #4CAF50;
            color: white;
            padding: 15px 30px;
            border: none;
            border-radius: 5px;
            cursor: pointer;
            font-size: 16px;
        }
        .result {
            margin-top: 20px;
            padding: 20px;
            border-radius: 5px;
        }
        .human {
            background: #d4edda;
            color: #155724;
        }
        .bot {
            background: #f8d7da;
            color: #721c24;
        }
    </style>
</head>
<body>
    <h1>🤖 Humanity Badge - Live Demo</h1>
    <p>This demo simulates a high-risk login form protected by behavioral biometrics.</p>
    
    <form class="demo-form" id="login-form">
        <h2>Demo Login Form</h2>
        <input type="email" placeholder="Email" required />
        <input type="password" placeholder="Password" required />
        <button type="submit">Login</button>
    </form>
    
    <div id="result"></div>
    
    <script src="demo.js"></script>
</body>
</html>
```

#### Hour 25-26: Final Testing

**Test Cases:**
1. ✅ Normal human typing → Score 70-90%
2. ✅ Very fast consistent typing (bot simulation) → Score <50%
3. ✅ No mouse movement → Score <60%
4. ✅ Extension loads on all pages
5. ✅ Audit logs are created

---

## ⚡ QUICK START GUIDE (For You)

### **What to Do NOW (Next 2 Hours):**

1. **Create Project Folder:**
```bash
mkdir humanity-badge
cd humanity-badge
```

2. **Set up data collection page** (I'll create it for you)

3. **Collect 20-30 human samples** (you + teammates type the challenge)

4. **Build Chrome extension skeleton**

5. **Implement feature extraction**

6. **Test with simple scoring logic**

---

## 🎯 DELIVERABLES FOR HACKATHON

### Must Have (Core):
- ✅ Working Chrome extension
- ✅ Data collection tool
- ✅ Feature extraction (12D vector)
- ✅ Simple scoring algorithm (70% threshold)
- ✅ Demo website
- ✅ Audit logging (SHA-256)

### Nice to Have (Bonus):
- ✅ Trained ML model (Isolation Forest)
- ✅ Dashboard showing audit logs
- ✅ Mobile detection support
- ✅ SIEM integration demo

---

## 💡 CHANGES/IMPROVEMENTS I RECOMMEND

### Technical Improvements:
1. **Use Neural Network instead of Isolation Forest** (easier to deploy in browser with TensorFlow.js)
2. **Add more features** (15-20 instead of 12 for better accuracy)
3. **Adaptive thresholding** (adjust 70% based on context)
4. **Mobile support** (gyroscope, touch pressure)

### Demo Improvements:
1. **Live accuracy display** (show score in real-time as user types)
2. **Visual feedback** (green/red progress bar)
3. **Comparison mode** (show human vs bot side-by-side)
4. **Statistics dashboard** (show collected data insights)

---

## 📊 SUCCESS METRICS

### For Judges:
- ✅ <2 second verification time
- ✅ >90% accuracy (human vs bot)
- ✅ Zero data sent to server (privacy)
- ✅ Working live demo

### For Users:
- ✅ Zero friction (no CAPTCHAs!)
- ✅ Works offline
- ✅ No personal data collected

---

## 🚀 READY TO BUILD?

Tell me:
1. "Start building" → I'll create all files step-by-step
2. "Show me data collection first" → I'll create the training tool
3. "Jump to Chrome extension" → I'll build the extension

**Which do you want to start with?** 🎯
