"""Creates the sample documents for a made-up shop, Himal Gear. Needs: pip install reportlab"""
from pathlib import Path

import docx
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate

HERE = Path(__file__).parent
s = getSampleStyleSheet()
SimpleDocTemplate(str(HERE / "returns-policy.pdf"), title="Returns policy").build([
    Paragraph("Himal Gear returns policy", s["Title"]),
    Paragraph("You can return unused items within 30 days of delivery for a full refund. Items must have their "
              "original tags. Refunds go back to the original payment method within 5 to 7 business days after we "
              "receive the item.", s["BodyText"]),
    Paragraph("Sale items can be exchanged for another size but cannot be refunded. Climbing ropes and helmets "
              "cannot be returned once opened, for safety reasons.", s["BodyText"]),
    PageBreak(),
    Paragraph("Damaged or wrong items", s["Heading1"]),
    Paragraph("If an item arrives damaged, send a photo within 48 hours of delivery. We will ship a replacement at "
              "no cost and you do not need to send the damaged item back.", s["BodyText"])])

d = docx.Document()
d.add_heading("Shipping guide", 1)
d.add_paragraph("Orders placed before 2 PM ship the same day, Sunday to Friday.")
d.add_heading("Delivery times and fees", 2)
t = d.add_table(rows=0, cols=3)
for row in (("Destination", "Delivery time", "Shipping fee"), ("Kathmandu Valley", "1 to 2 days", "Rs 100"),
            ("Rest of Nepal", "3 to 5 days", "Rs 250"), ("International", "10 to 15 days", "Rs 3500")):
    for cell, value in zip(t.add_row().cells, row):
        cell.text = value
d.add_paragraph("Shipping is free inside Nepal for orders over Rs 5000.")
d.add_heading("Tracking", 2)
d.add_paragraph("We send a tracking link by SMS when your order ships. If the link does not work after 24 hours, "
                "contact support with your order number.")
d.save(HERE / "shipping-guide.docx")

(HERE / "faq.txt").write_text("""# Payment methods
We accept eSewa, Khalti, Visa, Mastercard and cash on delivery. Cash on delivery is only available inside the Kathmandu Valley.

# Warranty
Tents and backpacks have a 2 year warranty against manufacturing defects. The warranty does not cover normal wear or accidental damage.

# Changing or cancelling an order
You can change or cancel an order until it ships. After it ships, please use the returns process instead.

# Store hours
Our Thamel store is open from 10 AM to 7 PM, Sunday to Friday. We are closed on Saturday.

# Tent care
Error code HG-204 on the tent pump means the battery is low. Charge the pump for 3 hours and try again.
""")
