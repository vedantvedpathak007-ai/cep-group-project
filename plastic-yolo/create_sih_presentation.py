from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

# Create presentation
prs = Presentation()
prs.slide_width = Inches(10)
prs.slide_height = Inches(7.5)

def add_title_slide(prs, title, subtitle=""):
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Add background color
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = RGBColor(0, 51, 102)  # Dark blue

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(2.5), Inches(9), Inches(1.5))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_frame.paragraphs[0].font.size = Pt(44)
    title_frame.paragraphs[0].font.bold = True
    title_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
    title_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

    # Subtitle
    if subtitle:
        subtitle_box = slide.shapes.add_textbox(Inches(0.5), Inches(4.2), Inches(9), Inches(1))
        subtitle_frame = subtitle_box.text_frame
        subtitle_frame.text = subtitle
        subtitle_frame.paragraphs[0].font.size = Pt(24)
        subtitle_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
        subtitle_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

def add_content_slide(prs, title, content_items):
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    # Title
    title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
    title_frame = title_box.text_frame
    title_frame.text = title
    title_frame.paragraphs[0].font.size = Pt(32)
    title_frame.paragraphs[0].font.bold = True
    title_frame.paragraphs[0].font.color.rgb = RGBColor(0, 51, 102)

    # Content
    content_box = slide.shapes.add_textbox(Inches(0.8), Inches(1.5), Inches(8.4), Inches(5.5))
    text_frame = content_box.text_frame
    text_frame.word_wrap = True

    for item in content_items:
        p = text_frame.add_paragraph()
        p.text = item
        p.level = 0
        p.font.size = Pt(18)
        p.space_after = Pt(12)

# Slide 1: Title Slide
add_title_slide(prs, "SMART INDIA HACKATHON 2026",
                "AI-ENABLED MAN-OVERBOARD DETECTION,\nLOCALIZATION & RESCUE ASSISTANCE")

# Slide 2: Problem Statement
add_content_slide(prs, "PROBLEM STATEMENT", [
    "Develop an AI-enabled, internet-independent maritime safety system that can:",
    "",
    "• Automatically detect when a crew member falls overboard",
    "• Identify who has fallen",
    "• Transmit their last reliable location to the vessel",
    "• Continuously predict their probable location using wind, waves and ocean currents",
    "• Recommend the most effective rescue/search path"
])

# Slide 3: Solution Overview
add_content_slide(prs, "SOLUTION OVERVIEW", [
    "Complete 6-Component System:",
    "",
    "1. Smart Wearable with IMU + GNSS + Water Sensor + Radio",
    "2. AI Sensor Fusion for fall detection",
    "3. Instant Local Alert (Ship communication)",
    "4. Dynamic Drift Prediction",
    "5. Probability Search Map",
    "6. Rescue Decision Support"
])

# Slide 4: Smart Wearable + AI Sensor Fusion
add_content_slide(prs, "SMART WEARABLE + AI SENSOR FUSION", [
    "1. SMART WEARABLE",
    "   • IMU + GNSS + Water Sensor + Radio",
    "   • Continuously monitors crew movement and location",
    "",
    "2. AI SENSOR FUSION",
    "   • Accelerometer + Gyroscope + Water Contact + GNSS",
    "   • Detects abnormal fall patterns",
    "   • Calculates MOB probability, reducing false alarms"
])

# Slide 5: Local Alert + Drift Prediction
add_content_slide(prs, "LOCAL ALERT + DRIFT PREDICTION", [
    "3. INSTANT LOCAL ALERT",
    "   • Wearable → Local Radio → Ship",
    "   • Sends crew ID, time & last reliable location",
    "   • No internet/cloud connectivity needed",
    "",
    "4. DYNAMIC DRIFT PREDICTION",
    "   • Last Location + Wind + Ocean Current + Waves + Time",
    "   • Physics-based drift model + ML correction",
    "   • Predicts the casualty's movement"
])

# Slide 6: Search Map + Rescue Support
add_content_slide(prs, "SEARCH MAP + RESCUE SUPPORT", [
    "5. PROBABILITY SEARCH MAP",
    "   • Monte Carlo simulation",
    "   • Generates probable search regions",
    "   • More reliable than single outdated coordinate",
    "",
    "6. RESCUE DECISION SUPPORT",
    "   • Ship position + heading + speed + casualty probability",
    "   • Recommends optimized search/interception trajectory"
])

# Slide 7: WORKFLOW DIAGRAM 1 - System Architecture
slide = prs.slides.add_slide(prs.slide_layouts[6])
title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
title_frame = title_box.text_frame
title_frame.text = "SYSTEM WORKFLOW - ARCHITECTURE"
title_frame.paragraphs[0].font.size = Pt(32)
title_frame.paragraphs[0].font.bold = True
title_frame.paragraphs[0].font.color.rgb = RGBColor(0, 51, 102)

# Workflow boxes
y_start = 1.3
box_height = 0.8
spacing = 0.3

# Box 1: Wearable Device
box1 = slide.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
box1.fill.solid()
box1.fill.fore_color.rgb = RGBColor(70, 130, 180)
box1.line.color.rgb = RGBColor(0, 0, 0)
text_frame = box1.text_frame
text_frame.text = "WEARABLE DEVICE\nIMU + GNSS + Water Sensor"
text_frame.paragraphs[0].font.size = Pt(14)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Arrow 1
arrow1 = slide.shapes.add_connector(2, Inches(4.5), Inches(y_start + box_height/2),
                                     Inches(5.5), Inches(y_start + box_height/2))
arrow1.line.color.rgb = RGBColor(0, 0, 0)
arrow1.line.width = Pt(2)

# Box 2: AI Detection
y_start += box_height + spacing
box2 = slide.shapes.add_shape(1, Inches(5.5), Inches(y_start), Inches(3.5), Inches(box_height))
box2.fill.solid()
box2.fill.fore_color.rgb = RGBColor(255, 140, 0)
box2.line.color.rgb = RGBColor(0, 0, 0)
text_frame = box2.text_frame
text_frame.text = "AI SENSOR FUSION\nFall Detection + MOB Classification"
text_frame.paragraphs[0].font.size = Pt(14)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Arrow 2
arrow2 = slide.shapes.add_connector(2, Inches(7.25), Inches(y_start + box_height),
                                     Inches(7.25), Inches(y_start + box_height + 0.3))
arrow2.line.color.rgb = RGBColor(0, 0, 0)
arrow2.line.width = Pt(2)

# Box 3: Local Alert
y_start += box_height + spacing + 0.3
box3 = slide.shapes.add_shape(1, Inches(5.5), Inches(y_start), Inches(3.5), Inches(box_height))
box3.fill.solid()
box3.fill.fore_color.rgb = RGBColor(220, 20, 60)
box3.line.color.rgb = RGBColor(0, 0, 0)
text_frame = box3.text_frame
text_frame.text = "INSTANT LOCAL ALERT\nRadio to Ship (No Internet)"
text_frame.paragraphs[0].font.size = Pt(14)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Arrow 3
arrow3 = slide.shapes.add_connector(2, Inches(5.5), Inches(y_start + box_height/2),
                                     Inches(4.5), Inches(y_start + box_height/2))
arrow3.line.color.rgb = RGBColor(0, 0, 0)
arrow3.line.width = Pt(2)

# Box 4: Drift Prediction
y_start += box_height + spacing
box4 = slide.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
box4.fill.solid()
box4.fill.fore_color.rgb = RGBColor(34, 139, 34)
box4.line.color.rgb = RGBColor(0, 0, 0)
text_frame = box4.text_frame
text_frame.text = "DRIFT PREDICTION\nWind + Current + Waves + ML"
text_frame.paragraphs[0].font.size = Pt(14)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Arrow 4
arrow4 = slide.shapes.add_connector(2, Inches(2.75), Inches(y_start + box_height),
                                     Inches(2.75), Inches(y_start + box_height + 0.3))
arrow4.line.color.rgb = RGBColor(0, 0, 0)
arrow4.line.width = Pt(2)

# Box 5: Search Map & Rescue
y_start += box_height + spacing + 0.3
box5 = slide.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
box5.fill.solid()
box5.fill.fore_color.rgb = RGBColor(138, 43, 226)
box5.line.color.rgb = RGBColor(0, 0, 0)
text_frame = box5.text_frame
text_frame.text = "SEARCH MAP + RESCUE PATH\nMonte Carlo + Optimization"
text_frame.paragraphs[0].font.size = Pt(14)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Slide 8: WORKFLOW DIAGRAM 2 - Data Flow
slide = prs.slides.add_slide(prs.slide_layouts[6])
title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
title_frame = title_box.text_frame
title_frame.text = "SYSTEM WORKFLOW - DATA FLOW"
title_frame.paragraphs[0].font.size = Pt(32)
title_frame.paragraphs[0].font.bold = True
title_frame.paragraphs[0].font.color.rgb = RGBColor(0, 51, 102)

# Create three columns
col1_x = 0.5
col2_x = 3.7
col3_x = 6.9
col_width = 2.8
y_pos = 1.5

# Column 1: INPUT
input_box = slide.shapes.add_shape(1, Inches(col1_x), Inches(y_pos), Inches(col_width), Inches(0.6))
input_box.fill.solid()
input_box.fill.fore_color.rgb = RGBColor(70, 130, 180)
input_box.line.color.rgb = RGBColor(0, 0, 0)
text_frame = input_box.text_frame
text_frame.text = "INPUT SENSORS"
text_frame.paragraphs[0].font.size = Pt(16)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Input details
input_details = slide.shapes.add_textbox(Inches(col1_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = input_details.text_frame
text_frame.word_wrap = True
items = ["• Accelerometer", "• Gyroscope", "• GNSS Location", "• Water Contact", "• Timestamp", "• Crew ID"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Column 2: PROCESSING
process_box = slide.shapes.add_shape(1, Inches(col2_x), Inches(y_pos), Inches(col_width), Inches(0.6))
process_box.fill.solid()
process_box.fill.fore_color.rgb = RGBColor(255, 140, 0)
process_box.line.color.rgb = RGBColor(0, 0, 0)
text_frame = process_box.text_frame
text_frame.text = "AI PROCESSING"
text_frame.paragraphs[0].font.size = Pt(16)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Process details
process_details = slide.shapes.add_textbox(Inches(col2_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = process_details.text_frame
text_frame.word_wrap = True
items = ["• Fall Pattern Analysis", "• MOB Classification", "• Drift Calculation", "• Monte Carlo Sim", "• Path Optimization"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Column 3: OUTPUT
output_box = slide.shapes.add_shape(1, Inches(col3_x), Inches(y_pos), Inches(col_width), Inches(0.6))
output_box.fill.solid()
output_box.fill.fore_color.rgb = RGBColor(34, 139, 34)
output_box.line.color.rgb = RGBColor(0, 0, 0)
text_frame = output_box.text_frame
text_frame.text = "OUTPUT ACTIONS"
text_frame.paragraphs[0].font.size = Pt(16)
text_frame.paragraphs[0].font.bold = True
text_frame.paragraphs[0].font.color.rgb = RGBColor(255, 255, 255)
text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE

# Output details
output_details = slide.shapes.add_textbox(Inches(col3_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = output_details.text_frame
text_frame.word_wrap = True
items = ["• Alert to Ship", "• Crew ID", "• Last Location", "• Predicted Position", "• Search Map", "• Rescue Path"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Arrows between columns
arrow1 = slide.shapes.add_connector(2, Inches(col1_x + col_width), Inches(y_pos + 0.3),
                                     Inches(col2_x), Inches(y_pos + 0.3))
arrow1.line.color.rgb = RGBColor(0, 0, 0)
arrow1.line.width = Pt(3)

arrow2 = slide.shapes.add_connector(2, Inches(col2_x + col_width), Inches(y_pos + 0.3),
                                     Inches(col3_x), Inches(y_pos + 0.3))
arrow2.line.color.rgb = RGBColor(0, 0, 0)
arrow2.line.width = Pt(3)

# Slide 9: Hardware Design
add_content_slide(prs, "WEARABLE BAND - COMPONENT PLACEMENT", [
    "1. IMU (Accelerometer + Gyroscope) - Inner side, top center",
    "2. GNSS Module - Top surface for satellite reception",
    "3. Water Contact Sensor - Inner side, bottom edge",
    "4. Microcontroller (ESP32) - Inner side, below display",
    "5. Radio/Communication Module - Next to microcontroller",
    "6. Battery - Along the length for balance and comfort"
])

# Slide 10: Key Features
add_content_slide(prs, "KEY FEATURES", [
    "✓ Crew ID Identification",
    "",
    "✓ Local Communication (No Internet Required)",
    "",
    "✓ Real-time Fall Detection",
    "",
    "✓ Drift Prediction with ML",
    "",
    "✓ Optimized Search Path"
])

# Slide 11: Detection & Metrics
add_content_slide(prs, "HOW WILL WE DETECT & MEASURE", [
    "MOB Detection Metrics:",
    "• Precision / Recall / F1 Score / False Alarms",
    "",
    "Localization Metrics:",
    "• Position Error",
    "",
    "Prediction Metrics:",
    "• Drift RMSE / Probability Coverage",
    "",
    "Rescue Metrics:",
    "• Search Area Reduction / Time-to-Intercept"
])

# Slide 12: Impact
add_content_slide(prs, "IMPACT", [
    "✓ Faster Detection",
    "   Automatic MOB detection reduces dependence on manual observation",
    "",
    "✓ Better Localization",
    "   Moves from last known position to predicted position",
    "",
    "✓ Smaller Search Area",
    "   Prioritizes high-probability regions",
    "",
    "✓ Dynamic Prediction",
    "   Adapts to changing wind, current and waves",
    "",
    "✓ Internet Independent",
    "   Critical alert operates through local communication"
])

# Slide 13: Impact and Benefits
add_content_slide(prs, "IMPACT AND BENEFITS", [
    "FOR CREW AND SHIPPING COMPANIES:",
    "• Faster detection = higher chance of survival",
    "• Improved safety compliance and reputation",
    "",
    "SOCIAL IMPACT:",
    "• Saves lives in one of the most dangerous marine emergencies",
    "• Supports safer working conditions for sailors",
    "",
    "ECONOMIC IMPACT:",
    "• Reduces loss due to prolonged search and rescue",
    "• Lowers insurance and legal liabilities",
    "",
    "ENVIRONMENTAL IMPACT:",
    "• Optimal fuel usage through efficient search path",
    "• Supports sustainable & responsible maritime operations"
])

# Slide 14: Research Insights
add_content_slide(prs, "KEY RESEARCH INSIGHTS", [
    "✓ MOB incidents are time critical",
    "   Cold water cases show recovery window can be < 11 min on average",
    "",
    "✓ Wearable sensors provide reliable detection",
    "   Even in low visibility and at night",
    "",
    "✓ Drift prediction significantly improves search efficiency",
    "   Using wind, current and wave data"
])

# Slide 15: References
add_content_slide(prs, "REFERENCES", [
    "• Choi, Y., et al. (2024). Wearable Sensor-Based Man-Overboard Detection",
    "  Journal of Marine Science and Engineering, 12(2), 356",
    "",
    "• Marine Accident Investigation Branch (MAIB). (2021)",
    "  Man Overboard: Learning from Accident Analysis",
    "",
    "• IMO. (2018). Casualty Investigation Code",
    "",
    "• USCG. (2017). Man Overboard Prevention, Detection and Recovery",
    "",
    "• ITU-R. (2019). LoRa and LPWAN Applications in Maritime"
])

# Slide 16: Thank You
add_title_slide(prs, "THANK YOU", "Smart India Hackathon 2026")

# Save presentation
prs.save('SIH_2026_MOB_Detection_Presentation.pptx')
print("Presentation created successfully: SIH_2026_MOB_Detection_Presentation.pptx")
