from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.dml.color import RGBColor

# Load the original presentation
prs = Presentation(r'C:\Users\LOQ\Downloads\FINAL PPT.pptx')

print(f"Original presentation has {len(prs.slides)} slides")

# Get a blank layout (usually index 6, but let's find it)
blank_layout = None
for layout in prs.slide_layouts:
    if len(layout.placeholders) == 0 or layout.name.lower() == 'blank':
        blank_layout = layout
        break

# If no blank layout found, use the last layout
if blank_layout is None:
    blank_layout = prs.slide_layouts[len(prs.slide_layouts) - 1]

# Slide 1: WORKFLOW DIAGRAM - System Architecture
slide1 = prs.slides.add_slide(blank_layout)

# Add title
title_box = slide1.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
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
box1 = slide1.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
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
arrow1 = slide1.shapes.add_connector(2, Inches(4.5), Inches(y_start + box_height/2),
                                      Inches(5.5), Inches(y_start + box_height/2))
arrow1.line.color.rgb = RGBColor(0, 0, 0)
arrow1.line.width = Pt(2)

# Box 2: AI Detection
y_start += box_height + spacing
box2 = slide1.shapes.add_shape(1, Inches(5.5), Inches(y_start), Inches(3.5), Inches(box_height))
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
arrow2 = slide1.shapes.add_connector(2, Inches(7.25), Inches(y_start + box_height),
                                      Inches(7.25), Inches(y_start + box_height + 0.3))
arrow2.line.color.rgb = RGBColor(0, 0, 0)
arrow2.line.width = Pt(2)

# Box 3: Local Alert
y_start += box_height + spacing + 0.3
box3 = slide1.shapes.add_shape(1, Inches(5.5), Inches(y_start), Inches(3.5), Inches(box_height))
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
arrow3 = slide1.shapes.add_connector(2, Inches(5.5), Inches(y_start + box_height/2),
                                      Inches(4.5), Inches(y_start + box_height/2))
arrow3.line.color.rgb = RGBColor(0, 0, 0)
arrow3.line.width = Pt(2)

# Box 4: Drift Prediction
y_start += box_height + spacing
box4 = slide1.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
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
arrow4 = slide1.shapes.add_connector(2, Inches(2.75), Inches(y_start + box_height),
                                      Inches(2.75), Inches(y_start + box_height + 0.3))
arrow4.line.color.rgb = RGBColor(0, 0, 0)
arrow4.line.width = Pt(2)

# Box 5: Search Map & Rescue
y_start += box_height + spacing + 0.3
box5 = slide1.shapes.add_shape(1, Inches(1), Inches(y_start), Inches(3.5), Inches(box_height))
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

# Slide 2: WORKFLOW DIAGRAM - Data Flow
slide2 = prs.slides.add_slide(blank_layout)

# Add title
title_box = slide2.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(9), Inches(0.8))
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
input_box = slide2.shapes.add_shape(1, Inches(col1_x), Inches(y_pos), Inches(col_width), Inches(0.6))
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
input_details = slide2.shapes.add_textbox(Inches(col1_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = input_details.text_frame
text_frame.word_wrap = True
items = ["• Accelerometer", "• Gyroscope", "• GNSS Location", "• Water Contact", "• Timestamp", "• Crew ID"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Column 2: PROCESSING
process_box = slide2.shapes.add_shape(1, Inches(col2_x), Inches(y_pos), Inches(col_width), Inches(0.6))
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
process_details = slide2.shapes.add_textbox(Inches(col2_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = process_details.text_frame
text_frame.word_wrap = True
items = ["• Fall Pattern Analysis", "• MOB Classification", "• Drift Calculation", "• Monte Carlo Sim", "• Path Optimization"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Column 3: OUTPUT
output_box = slide2.shapes.add_shape(1, Inches(col3_x), Inches(y_pos), Inches(col_width), Inches(0.6))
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
output_details = slide2.shapes.add_textbox(Inches(col3_x), Inches(y_pos + 0.8), Inches(col_width), Inches(4))
text_frame = output_details.text_frame
text_frame.word_wrap = True
items = ["• Alert to Ship", "• Crew ID", "• Last Location", "• Predicted Position", "• Search Map", "• Rescue Path"]
for item in items:
    p = text_frame.add_paragraph()
    p.text = item
    p.font.size = Pt(14)
    p.space_after = Pt(8)

# Arrows between columns
arrow1 = slide2.shapes.add_connector(2, Inches(col1_x + col_width), Inches(y_pos + 0.3),
                                      Inches(col2_x), Inches(y_pos + 0.3))
arrow1.line.color.rgb = RGBColor(0, 0, 0)
arrow1.line.width = Pt(3)

arrow2 = slide2.shapes.add_connector(2, Inches(col2_x + col_width), Inches(y_pos + 0.3),
                                      Inches(col3_x), Inches(y_pos + 0.3))
arrow2.line.color.rgb = RGBColor(0, 0, 0)
arrow2.line.width = Pt(3)

# Save the presentation with a new name
output_path = r'C:\Users\LOQ\Downloads\FINAL PPT_with_workflow.pptx'
prs.save(output_path)
print(f"Presentation updated successfully!")
print(f"New presentation has {len(prs.slides)} slides")
print(f"Saved as: {output_path}")
