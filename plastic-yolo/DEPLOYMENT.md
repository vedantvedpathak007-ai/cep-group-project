# 🚀 Deployment Guide - Humanity Badge

**Last Updated:** September 15, 2026, 8:55 PM IST  
**Status:** Ready to Deploy ✅

---

## Option 1: Netlify Drop (EASIEST - 30 Seconds!)

### Steps:
1. Go to: **https://app.netlify.com/drop**
2. Drag the `demo-website` folder onto the page
3. Done! You'll get a live URL like: `https://humanity-badge-abc123.netlify.app`

### What You Get:
- ✅ Live demo website
- ✅ HTTPS enabled
- ✅ Custom domain (optional)
- ✅ Free hosting
- ✅ Auto-updates on file changes

---

## Option 2: Netlify CLI (Automated)

### Install Netlify CLI:
```bash
npm install -g netlify-cli
```

### Deploy:
```bash
cd "C:\Users\LOQ\Desktop\Claude code\humanity-badge"
netlify deploy --dir=demo-website --prod
```

### First Time Setup:
- You'll be asked to login to Netlify (opens browser)
- Choose "Create & configure a new site"
- Site name: `humanity-badge-vit`
- Done!

---

## Option 3: GitHub Pages (Manual Push)

Since GitHub CLI isn't installed, use manual upload:

### Steps:
1. Go to: **https://github.com/new**
2. Repository name: `humanity-badge`
3. Public repository
4. Click "Create repository"
5. Follow instructions to push existing code:

```bash
cd "C:\Users\LOQ\Desktop\Claude code\humanity-badge"
git remote add origin https://github.com/[YOUR-USERNAME]/humanity-badge.git
git branch -M main
git push -u origin main
```

6. Go to Settings → Pages
7. Source: Deploy from branch `main`
8. Folder: `/demo-website`
9. Save

Live at: `https://[YOUR-USERNAME].github.io/humanity-badge/`

---

## Option 4: Vercel (Alternative)

### Install Vercel CLI:
```bash
npm install -g vercel
```

### Deploy:
```bash
cd "C:\Users\LOQ\Desktop\Claude code\humanity-badge\demo-website"
vercel --prod
```

---

## 🎯 Recommended: Netlify Drop (Option 1)

**Why?**
- Zero configuration
- 30 seconds to live
- No CLI installation needed
- Perfect for hackathon demos

---

## 📋 Post-Deployment Checklist

After deploying:

- [ ] Test the live URL
- [ ] Type challenge phrase - verify human detection works
- [ ] Test bot simulation - verify it detects bots
- [ ] Check on mobile device
- [ ] Share URL with teammates
- [ ] Add URL to presentation slides
- [ ] Create QR code (use qr-code-generator.com)

---

## 🔗 URLs to Save

Once deployed, save these:

**Live Demo URL:**
```
[PASTE YOUR NETLIFY/GITHUB URL HERE]
```

**QR Code Image:**
```
[SAVE QR CODE PNG FOR PRESENTATION]
```

**GitHub Repository:**
```
[YOUR REPO URL]
```

---

## 🎥 For Presentation

Add this slide:

**"Try It Yourself!"**
- QR Code (big and centered)
- Live URL below
- "Scan to test the demo"
- "Works on phone too!"

---

## 🐛 Troubleshooting

**Issue:** Demo doesn't load
- Check browser console (F12)
- Ensure JavaScript is enabled
- Try different browser (Chrome recommended)

**Issue:** Features don't work
- Must be HTTPS (not local file://)
- Check if crypto API is available
- Netlify/GitHub Pages provide HTTPS automatically

**Issue:** Slow loading
- Demo is 100% client-side
- No backend dependencies
- Should load in <1 second

---

## 📊 Analytics (Optional)

To track demo usage, add to `demo-website/index.html` (before `</body>`):

```html
<!-- Simple analytics -->
<script>
  console.log('Demo loaded at:', new Date().toISOString());
  // Add Google Analytics or Plausible here if needed
</script>
```

---

## 🎯 Next Steps After Deployment

1. ✅ Deploy demo (this guide)
2. 📸 Take screenshots of live site
3. 🎥 Record demo video
4. 📱 Test on mobile
5. 👥 Share with team for feedback
6. 🎨 Add to pitch deck
7. 📋 Practice presentation with live link

---

**Built for Smart India Hackathon 2026**  
**Team VIT - Humanity Badge**
