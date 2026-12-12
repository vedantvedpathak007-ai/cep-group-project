"""
Check Dataset Collection Progress
"""
import os

# Folders to check
folders = {
    'PET': 'data/raw/PET',
    'HDPE': 'data/raw/HDPE',
    'Other': 'data/raw/Other'
}

print("=" * 60)
print("DATASET COLLECTION PROGRESS")
print("=" * 60)

total = 0
for category, path in folders.items():
    if os.path.exists(path):
        count = len([f for f in os.listdir(path) if f.endswith(('.jpg', '.jpeg', '.png'))])
        total += count
        status = "[OK]" if count > 0 else "[  ]"
        print(f"\n{status} {category:10} : {count:3} images")
    else:
        print(f"\n[!] {category:10} : Folder not found")

print("\n" + "=" * 60)
print(f"TOTAL COLLECTED: {total} images")
print("=" * 60)

# Target tracking
target_week1 = 200
progress = (total / target_week1) * 100
print(f"\n[TARGET] Week 1 Target: {total}/{target_week1} ({progress:.1f}%)")

if total == 0:
    print("\n💡 TIP: Start collecting photos now!")
    print("   Use your phone camera to photograph plastic items")
elif total < 50:
    print("\n👍 Good start! Keep going!")
elif total < 100:
    print("\n🔥 Great progress! You're doing well!")
elif total < 200:
    print("\n🚀 Excellent! Almost there!")
else:
    print("\n🎉 TARGET REACHED! Ready for labeling!")

print("\n" + "=" * 60)
