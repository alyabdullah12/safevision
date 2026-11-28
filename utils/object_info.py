"""
utils/object_info.py — Local, offline knowledge base for detected object
classes (the "AI Information" panel).

WHY LOCAL RATHER THAN AN LLM CALL:
This project already runs a real-time video pipeline; adding a network call
into the hot detection loop (or even on click, per-object, per-session)
would add latency and an external dependency for no real accuracy benefit —
COCO's 80 classes are a small, closed, well-known set. Writing the facts
here directly means:
  - No API key required, nothing to configure, works fully offline
    (section 8 of the design brief: local fallback / no API key needed).
  - No risk of an LLM inventing specifics for a generic "chair" or "cup".
  - Zero added latency in the detection loop.

Each entry is short, general, and deliberately non-specific (no invented
statistics, model numbers, or claims about the exact detected instance —
we only know its class, not its brand, condition, or history). Unknown or
uncommon classes fall back to a generic, honest "not much is known from a
generic detection" entry rather than fabricating content.
"""

from __future__ import annotations

from typing import Dict, TypedDict


class ObjectInfo(TypedDict):
    description: str
    uses: str
    risks: str


_INFO: Dict[str, ObjectInfo] = {
    "person": {
        "description": "A human being detected by the pose/person model.",
        "uses": "Customers, staff, and visitors are the normal subjects in a retail or public space.",
        "risks": "None inherent to being a person. This system flags behavior patterns for human review — it never identifies who someone is.",
    },
    "bicycle": {
        "description": "A pedal-powered two-wheeled vehicle.",
        "uses": "Personal transport, exercise, and short-distance delivery.",
        "risks": "Can obstruct walkways or entrances if left unattended; theft target due to resale value.",
    },
    "car": {
        "description": "A four-wheeled motor vehicle for passenger transport.",
        "uses": "Personal and commercial transport.",
        "risks": "Moving vehicles near pedestrian areas pose collision risk; parked cars can obstruct sightlines or exits.",
    },
    "motorcycle": {
        "description": "A two-wheeled motor vehicle.",
        "uses": "Personal transport, often faster and more maneuverable than a car in traffic.",
        "risks": "Higher rider injury risk in a collision than an enclosed vehicle; can be ridden or parked in restricted pedestrian areas.",
    },
    "airplane": {
        "description": "A fixed-wing powered aircraft.",
        "uses": "Long-distance passenger and cargo transport.",
        "risks": "Not typically relevant to indoor/retail monitoring — likely a toy, image, or advertisement if detected indoors.",
    },
    "bus": {
        "description": "A large motor vehicle for carrying many passengers.",
        "uses": "Public and private mass transit.",
        "risks": "Large blind spots; can obstruct sightlines to entrances/exits when parked nearby.",
    },
    "train": {
        "description": "A rail-guided vehicle for passenger or freight transport.",
        "uses": "Mass transit and freight logistics.",
        "risks": "Not typically relevant to indoor monitoring.",
    },
    "truck": {
        "description": "A motor vehicle built for transporting goods.",
        "uses": "Freight delivery and commercial transport, common near loading docks.",
        "risks": "Large blind spots for the driver; loading/unloading activity near truck can be a security-relevant zone.",
    },
    "boat": {
        "description": "A watercraft for transport on water.",
        "uses": "Transport, recreation, or fishing.",
        "risks": "Not typically relevant to indoor/retail monitoring.",
    },
    "traffic light": {
        "description": "A signal device that controls vehicle and pedestrian flow at intersections.",
        "uses": "Traffic and pedestrian safety control.",
        "risks": "None — a fixed infrastructure object.",
    },
    "fire hydrant": {
        "description": "A connection point for firefighters to access a water supply.",
        "uses": "Emergency fire suppression.",
        "risks": "Must remain unobstructed by law in most jurisdictions — blocking access is a safety hazard.",
    },
    "stop sign": {
        "description": "A traffic control sign requiring vehicles to come to a complete stop.",
        "uses": "Intersection and traffic safety.",
        "risks": "None — a fixed infrastructure object.",
    },
    "parking meter": {
        "description": "A device that collects payment for parking in a space.",
        "uses": "Regulating and charging for street parking.",
        "risks": "None — a fixed infrastructure object.",
    },
    "bench": {
        "description": "A long seat for multiple people.",
        "uses": "Public or semi-public seating.",
        "risks": "Can become a trip hazard or obstruction if placed in a walkway.",
    },
    "bird": {
        "description": "A feathered, winged animal.",
        "uses": "Wildlife; occasionally kept as pets.",
        "risks": "Indoors, may indicate a pest-control or hygiene concern in a retail environment.",
    },
    "cat": {
        "description": "A small domesticated feline.",
        "uses": "Common household pet.",
        "risks": "Store policy on animals may apply; can be a trip hazard.",
    },
    "dog": {
        "description": "A domesticated canine.",
        "uses": "Common pet; also used as service or working animals.",
        "risks": "Store policy on animals may apply (service animals are typically protected by law); can startle other customers.",
    },
    "horse": {
        "description": "A large domesticated hoofed mammal.",
        "uses": "Riding, work, and companionship.",
        "risks": "Not typically relevant indoors.",
    },
    "sheep": {"description": "A domesticated grazing mammal.", "uses": "Livestock, wool and food production.", "risks": "Not typically relevant indoors."},
    "cow": {"description": "A domesticated grazing mammal.", "uses": "Livestock, dairy and food production.", "risks": "Not typically relevant indoors."},
    "elephant": {"description": "A large mammal with a trunk.", "uses": "Wildlife; found in zoos and sanctuaries.", "risks": "Not typically relevant indoors."},
    "bear": {"description": "A large mammal, often a wild or zoo animal.", "uses": "Wildlife.", "risks": "Not typically relevant indoors — likely a toy or image if detected."},
    "zebra": {"description": "A striped African wild equine.", "uses": "Wildlife.", "risks": "Not typically relevant indoors."},
    "giraffe": {"description": "A tall long-necked African mammal.", "uses": "Wildlife.", "risks": "Not typically relevant indoors."},
    "backpack": {
        "description": "A bag with straps, worn on the back.",
        "uses": "Carrying personal belongings, common for students, commuters, and shoppers.",
        "risks": "Can be used to conceal items; some retailers ask customers to keep backpacks in view or at the front of the body — store policy dependent.",
    },
    "umbrella": {
        "description": "A collapsible canopy used for protection from rain or sun.",
        "uses": "Weather protection.",
        "risks": "Can obstruct camera sightlines or a person's hands/face when open.",
    },
    "handbag": {
        "description": "A small bag typically carried by hand or over the shoulder.",
        "uses": "Carrying personal items, wallet, and phone.",
        "risks": "Can be used to conceal small items, same as any bag.",
    },
    "tie": {"description": "A strip of fabric worn around the neck, usually with formal attire.", "uses": "Formal or business dress.", "risks": "None."},
    "suitcase": {
        "description": "A rigid or semi-rigid case for carrying clothes and belongings while traveling.",
        "uses": "Travel luggage.",
        "risks": "Larger capacity than a handbag; unattended luggage is often treated as a security concern in public venues.",
    },
    "frisbee": {"description": "A flying disc toy.", "uses": "Recreation and sport.", "risks": "None."},
    "skis": {"description": "Long, narrow equipment for gliding over snow.", "uses": "Winter sport.", "risks": "None indoors beyond being an obstruction."},
    "snowboard": {"description": "A board for gliding over snow, ridden standing sideways.", "uses": "Winter sport.", "risks": "None indoors beyond being an obstruction."},
    "sports ball": {"description": "A ball used in an athletic sport.", "uses": "Recreation and sport.", "risks": "None."},
    "kite": {"description": "A tethered aircraft flown in the wind for recreation.", "uses": "Outdoor recreation.", "risks": "None indoors."},
    "baseball bat": {"description": "A smooth wooden or metal club used to hit a baseball.", "uses": "Sport.", "risks": "Could be perceived as a weapon depending on context — worth human review if behavior is also concerning."},
    "baseball glove": {"description": "A padded leather glove for catching a baseball.", "uses": "Sport.", "risks": "None."},
    "skateboard": {"description": "A short board with wheels, ridden standing.", "uses": "Recreation and transport.", "risks": "Riding indoors is a slip/collision hazard and is against most store policies."},
    "surfboard": {"description": "A long board used to ride ocean waves.", "uses": "Water sport.", "risks": "None indoors beyond being an obstruction."},
    "tennis racket": {"description": "A stringed paddle used to strike a tennis ball.", "uses": "Sport.", "risks": "None."},
    "bottle": {
        "description": "A narrow-necked container for holding liquid.",
        "uses": "Beverages, personal care products, or household liquids — a very common retail item.",
        "risks": "None inherent; a common item associated with shelf-interaction analysis in this system.",
    },
    "wine glass": {"description": "A stemmed glass for drinking wine.", "uses": "Dining and hospitality.", "risks": "Fragile — a breakage/spill hazard if dropped."},
    "cup": {"description": "A small open container for drinking.", "uses": "Beverages.", "risks": "None inherent."},
    "fork": {"description": "A pronged utensil for eating.", "uses": "Dining.", "risks": "Sharp tines — minor injury risk if mishandled."},
    "knife": {
        "description": "A bladed cutting tool.",
        "uses": "Food preparation, dining, or general cutting tasks.",
        "risks": "Can be a weapon depending on context and behavior — worth human review if combined with other concerning signals. Most detections are ordinary kitchenware.",
    },
    "spoon": {"description": "A utensil with a shallow bowl for eating or serving.", "uses": "Dining.", "risks": "None."},
    "bowl": {"description": "A round, open container for food or liquid.", "uses": "Dining and food storage.", "risks": "None."},
    "banana": {"description": "A curved yellow fruit.", "uses": "Food.", "risks": "None."},
    "apple": {"description": "A round fruit, commonly red or green.", "uses": "Food.", "risks": "None."},
    "sandwich": {"description": "Food consisting of filling between bread.", "uses": "Food.", "risks": "None."},
    "orange": {"description": "A round citrus fruit.", "uses": "Food.", "risks": "None."},
    "broccoli": {"description": "A green cruciferous vegetable.", "uses": "Food.", "risks": "None."},
    "carrot": {"description": "An orange root vegetable.", "uses": "Food.", "risks": "None."},
    "hot dog": {"description": "A cooked sausage served in a sliced bun.", "uses": "Food.", "risks": "None."},
    "pizza": {"description": "A baked dish of dough, sauce, and toppings.", "uses": "Food.", "risks": "None."},
    "donut": {"description": "A ring- or disc-shaped fried sweet pastry.", "uses": "Food.", "risks": "None."},
    "cake": {"description": "A baked sweet dessert.", "uses": "Food.", "risks": "None."},
    "chair": {"description": "A single seat with a back, usually for one person.", "uses": "Seating.", "risks": "Can be a trip hazard if left in a walkway."},
    "couch": {"description": "An upholstered seat for multiple people.", "uses": "Seating/furniture.", "risks": "None."},
    "potted plant": {"description": "A plant grown in a container.", "uses": "Decoration.", "risks": "Can obstruct camera sightlines if tall or dense."},
    "bed": {"description": "A furniture item for sleeping.", "uses": "Furniture, or a display item in a furniture retailer.", "risks": "None."},
    "dining table": {"description": "A table used for eating meals.", "uses": "Furniture, or a display item.", "risks": "None."},
    "toilet": {"description": "A plumbing fixture for sanitation.", "uses": "Restroom fixture.", "risks": "None."},
    "tv": {"description": "A television or large flat display screen.", "uses": "Media display, signage, or a retail item.", "risks": "None inherent; a common theft target due to value if it's stock rather than a fixture."},
    "laptop": {
        "description": "A portable personal computer.",
        "uses": "Work, study, or a retail electronics item.",
        "risks": "High resale value makes it a common target if it's store stock; otherwise a normal personal item.",
    },
    "mouse": {"description": "A handheld computer pointing device.", "uses": "Computer accessory.", "risks": "None."},
    "remote": {"description": "A handheld device for controlling electronics.", "uses": "TV/appliance control.", "risks": "None."},
    "keyboard": {"description": "A set of keys for typing on a computer.", "uses": "Computer accessory.", "risks": "None."},
    "cell phone": {
        "description": "A portable mobile telephone/computer.",
        "uses": "Communication, and increasingly used for mobile payment.",
        "risks": "High value and easily concealed; common retail theft target when it's store stock, otherwise a normal personal item.",
    },
    "microwave": {"description": "An appliance that heats food using microwave radiation.", "uses": "Food heating, or a retail appliance item.", "risks": "None."},
    "oven": {"description": "An appliance or chamber used for baking or heating food.", "uses": "Cooking, or a retail appliance item.", "risks": "None."},
    "toaster": {"description": "A small appliance for toasting bread.", "uses": "Kitchen appliance, or retail item.", "risks": "None."},
    "sink": {"description": "A plumbing fixture for washing.", "uses": "Kitchen/restroom fixture.", "risks": "None."},
    "refrigerator": {"description": "An appliance for cold food storage.", "uses": "Kitchen appliance, or retail item.", "risks": "None."},
    "book": {"description": "A bound set of printed or blank pages.", "uses": "Reading, reference, or retail item.", "risks": "None."},
    "clock": {"description": "A device for displaying the time.", "uses": "Timekeeping, fixture or retail item.", "risks": "None."},
    "vase": {"description": "A decorative container, often for flowers.", "uses": "Decoration, or retail item.", "risks": "Fragile — breakage risk if knocked over."},
    "scissors": {
        "description": "A hand tool with two pivoted blades for cutting.",
        "uses": "Cutting paper, fabric, or packaging.",
        "risks": "Sharp — could be perceived as a weapon depending on context and behavior; most detections are ordinary tools.",
    },
    "teddy bear": {"description": "A soft stuffed toy bear.", "uses": "Children's toy or gift item.", "risks": "None."},
    "hair drier": {"description": "An electric appliance for drying hair.", "uses": "Personal care, or retail item.", "risks": "None."},
    "toothbrush": {"description": "A small brush for cleaning teeth.", "uses": "Personal hygiene, or retail item.", "risks": "None."},
}

_FALLBACK: ObjectInfo = {
    "description": "A generic object detected by the model. No specific reference entry is available for this class.",
    "uses": "Unknown — not enough information from a generic detection to say more.",
    "risks": "None known. Treat as a normal, unremarkable object unless combined with other concerning behavioral signals.",
}


# Canonical display overrides for a few COCO labels that look awkward when
# simply title-cased (model still returns the raw string; we only change UI text).
_DISPLAY_OVERRIDES = {
    "tv": "TV",
    "hair drier": "Hair Dryer",
}


def format_class_name(cls_name: str) -> str:
    """
    Turn a raw model class string into a clean human-readable label for the UI
    and bounding-box overlays.

    Uses the model's actual class name — never invents a more specific type
    (no brand/make/model, no person identity). Falls back to "Unknown" only
    when the model truly provided no usable label.
    """
    raw = (cls_name or "").strip()
    if not raw:
        return "Unknown"
    key = raw.lower()
    if key in _DISPLAY_OVERRIDES:
        return _DISPLAY_OVERRIDES[key]
    # Title-case multi-word COCO labels ("sports ball" → "Sports Ball")
    return key.title()


def get_object_info(cls_name: str) -> ObjectInfo:
    """
    Return the local knowledge-base entry for a detected object class.
    Never invents specifics about the particular detected instance — only
    general, honest information about the class as a whole. Falls back to
    a generic, non-fabricated entry for anything not in the table.
    """
    return _INFO.get((cls_name or "").strip().lower(), _FALLBACK)
