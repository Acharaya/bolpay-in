"""Disjoint entity pools, Indian number word mappings, and ASR noise helpers for BolPay-IN."""

from __future__ import annotations

import random

# Strictly disjoint entity pools by split so evaluation tests real generalization, not memorization.
CONTACTS = {
    "train": [
        "Raju", "Priya", "Amit", "Neha", "Rohit", "Pooja", "Vikas", "Anjali",
        "Suresh", "Kavita", "Manish", "Sneha", "Deepak", "Ritu", "Karan", "Nisha",
        "Arjun", "Divya", "Nikhil", "Swati", "Tarun", "Komal", "Vivek", "Payal",
        "Gaurav", "Shruti", "Pradeep", "Aarti", "Papa", "Mummy", "Bhaiya", "Didi",
    ],
    "val": [
        "Kabir", "Meera", "Saurabh", "Tanya", "Rohan", "Ishita", "Mohit", "Preeti",
        "Akash", "Zoya", "Harsh", "Simran", "Varun", "Radhika", "Chacha", "Mausi",
    ],
    "test_iid": [
        "Devika", "Raghav", "Harpreet", "Ananya", "Kunal", "Bharti", "Sameer", "Rekha",
        "Pankaj", "Garima", "Aditya", "Sonam", "Ashok", "Kiran", "Nana", "Bhabhi",
    ],
    "test_adversarial": [
        "Siddharth", "Bhavna", "Imran", "Tejas", "Madhuri", "Farhan", "Nandini", "Yash",
        "Pallavi", "Chirag", "Ruksana", "Omkar", "Shilpa", "Zeeshan", "Jiju", "Fufa",
    ],
}

UPI_IDS = {
    "train": [
        "amit.verma@okaxis", "neha92@ybl", "raju.shop@paytm", "priya.k@oksbi",
        "vikas11@okicici", "rohit.m@ibl", "kirana.sharma@paytm", "chaiwala@ybl",
    ],
    "val": [
        "kabir.s@okaxis", "meera.j@ybl", "saurabh88@paytm", "tanya.p@oksbi",
    ],
    "test_iid": [
        "raghav.d@okicici", "devika77@oksbi", "harpreet@ybl", "kunal.m@axl",
    ],
    "test_adversarial": [
        "sid.deshmukh@okhdfcbank", "imran.khan99@ybl", "tejas.patil@paytm", "bhavna.r@ibl",
    ],
}

MERCHANTS = {
    "train": ["Gupta Kirana", "Sharma Medical", "Apna Mart", "Aggarwal Sweets", "BigBazaar", "DMart", "Reliance Fresh", "Metro Dairy"],
    "val": ["Verma Stores", "Healthy Care Pharmacy", "FreshBasket", "Bikanervala"],
    "test_iid": ["Patel Provision", "City Chemist", "More Supermarket", "Haldiram"],
    "test_adversarial": ["Joshi General Store", "MedPlus Corner", "Ratnadeep", "Kaveri Dairy"],
}

PHONES = {
    "train": ["9876543210", "9811223344", "9900112233", "9765432109", "9123456789", "9820112233", "9988776655", "9345678901"],
    "val": ["9810998877", "9711223399", "9920334455", "9650112288"],
    "test_iid": ["9833445566", "9910556677", "9769887766", "9599112244"],
    "test_adversarial": ["9845112299", "9958223311", "9701445588", "9619334477"],
}

BANKS = ["HDFC", "SBI", "ICICI", "Axis", "Kotak", "BOB", "PNB", "IDFC", "Canara"]

NOTES = {
    "train": ["chai", "dinner", "rent", "auto", "movie tickets", "lunch", "petrol", "gift", "milk", "medicine", "gym fee", "trip split"],
    "val": ["breakfast", "parking", "wifi share", "cake", "books", "courier"],
    "test_iid": ["coffee", "metro card", "laundry", "snacks", "concert pass", "stationery"],
    "test_adversarial": ["flat deposit", "birthday treat", "repair charge", "society maintenance", "cab share", "photocopy"],
}

BILL_PROVIDERS = {
    "electricity": ["BESCOM", "Tata Power", "Adani Electricity", "BSES Rajdhani", "MSEDCL", "UPPCL", "TANGEDCO"],
    "water": ["Delhi Jal Board", "BWSSB", "BMC Water", "HMWSSB"],
    "gas": ["Indane", "HP Gas", "Bharat Gas", "IGL", "Mahanagar Gas"],
    "broadband": ["JioFiber", "Airtel Xstream", "ACT Fibernet", "Hathway", "BSNL Fiber"],
    "dth": ["Tata Play", "Airtel Digital TV", "Dish TV", "Sun Direct"],
    "credit_card": ["HDFC", "ICICI", "SBI Card", "Axis", "Amex"],
    "fastag": ["Paytm FASTag", "ICICI FASTag", "HDFC FASTag", "NHAI FASTag"],
    "rent": ["Landlord", "NoBroker", "PG Owner"],
    "school_fee": ["DPS", "KV", "Ryan International", "St. Xavier"],
}

TELECOM_OPS = ["Jio", "Airtel", "Vi", "BSNL"]

GROCERY_ITEMS = {
    "train": [
        ("doodh", "litre"), ("aata", "kg"), ("chawal", "kg"), ("pyaaz", "kg"),
        ("tamatar", "kg"), ("aloo", "kg"), ("bread", "packet"), ("andey", "dozen"),
        ("cheeni", "kg"), ("tel", "litre"), ("paneer", "gram"), ("chai patti", "packet"),
        ("dahi", "packet"), ("butter", "packet"), ("dal", "kg"), ("namak", "packet"),
    ],
    "val": [
        ("bhindi", "kg"), ("ghee", "litre"), ("besan", "kg"), ("suji", "kg"),
        ("kela", "dozen"), ("maggi", "packet"),
    ],
    "test_iid": [
        ("gobhi", "piece"), ("seb", "kg"), ("poha", "kg"), ("curd", "cup"),
        ("peanut butter", "jar"), ("oats", "kg"),
    ],
    "test_adversarial": [
        ("palak", "bunch"), ("adrak", "gram"), ("hari mirch", "gram"), ("moong dal", "kg"),
        ("nimbu", "piece"), ("biscuit", "packet"),
    ],
}

FOOD_ITEMS = {
    "train": [
        ("masala dosa", "plate"), ("butter chicken", "plate"), ("veg biryani", "plate"),
        ("paneer tikka", "plate"), ("idli sambhar", "plate"), ("chole bhature", "plate"),
        ("momos", "plate"), ("margherita pizza", "piece"), ("cold coffee", "cup"),
        ("samosa", "piece"), ("rajma chawal", "bowl"), ("pao bhaji", "plate"),
    ],
    "val": [
        ("hyderabadi biryani", "plate"), ("kadhai paneer", "plate"), ("hakka noodles", "plate"),
        ("vada pav", "piece"), ("lassi", "glass"),
    ],
    "test_iid": [
        ("dal makhani", "bowl"), ("uttapam", "plate"), ("chicken roll", "piece"),
        ("manchurian", "plate"), ("masala chai", "cup"),
    ],
    "test_adversarial": [
        ("misal pav", "plate"), ("egg bhurji", "plate"), ("tandoori roti", "piece"),
        ("gulab jamun", "piece"), ("nimbu pani", "glass"),
    ],
}

FOOD_RESTAURANTS = {
    "train": ["Haldiram", "Bikanerwala", "Dominos", "Swiggy", "Zomato", "Darbar", "Sagar Ratna"],
    "val": ["Behrouz", "Wow Momo", "Saravana Bhavan"],
    "test_iid": ["Paradise", "Chaayos", "Faasos"],
    "test_adversarial": ["Meghana Foods", "MTR", "Barbeque Nation"],
}

LOCATIONS = {
    "train": [
        "Indiranagar", "Koramangala", "HSR Layout", "Whitefield", "Andheri West",
        "Bandra", "Connaught Place", "Noida Sector 62", "Gurgaon CyberHub",
        "Hitech City", "Banjara Hills", "MG Road", "Powai", "Lajpat Nagar",
        "Electronic City", "Airport", "Railway Station", "Office", "Ghar",
    ],
    "val": [
        "Jayanagar", "Dadar", "Saket", "Gachibowli", "Malviya Nagar", "Viman Nagar",
        "Salt Lake", "Bus Stand",
    ],
    "test_iid": [
        "Malleshwaram", "Lower Parel", "Dwarka", "Kukatpally", "Hinjewadi",
        "Park Street", "Gomti Nagar", "Metro Station",
    ],
    "test_adversarial": [
        "Hebbal", "Borivali East", "Pitampura", "Madhapur", "Baner",
        "Ballygunge", "Alambagh", "College Gate",
    ],
}

ORDER_IDS = {
    "train": {
        "food_order": ["SWG-9102", "ZMT-3345", "ORD-4821", "SWG-5514"],
        "grocery_order": ["BLK-6610", "ZPT-2094", "AMZ-7721", "ORD-3190"],
        "cab": ["OLA-8103", "UBR-4429", "RPD-1907", "ORD-6021"],
    },
    "val": {
        "food_order": ["SWG-8420", "ORD-5539"],
        "grocery_order": ["BLK-1198", "AMZ-4407"],
        "cab": ["OLA-3312", "UBR-7741"],
    },
    "test_iid": {
        "food_order": ["ZMT-6084", "ORD-7312"],
        "grocery_order": ["ZPT-9941", "AMZ-2856"],
        "cab": ["RPD-6420", "OLA-5188"],
    },
    "test_adversarial": {
        "food_order": ["SWG-1765", "ZMT-4499"],
        "grocery_order": ["BLK-5280", "ORD-8943"],
        "cab": ["UBR-9015", "RPD-3744"],
    },
}

# Rich Indian & Hinglish number expressions with exact canonical numeric values.
# Separated into standard/core vs harder compound forms for test_adversarial stress testing.
INDIAN_NUMBERS_CORE: list[tuple[str, int]] = [
    ("pachaas", 50),
    ("sau", 100),
    ("ek sau", 100),
    ("sawa sau", 125),
    ("dedh sau", 150),
    ("do sau", 200),
    ("dhai sau", 250),
    ("teen sau", 300),
    ("saadhe teen sau", 350),
    ("chaar sau", 400),
    ("paanch sau", 500),
    ("chheh sau", 600),
    ("saat sau", 700),
    ("aath sau", 800),
    ("nau sau", 900),
    ("hazar", 1000),
    ("ek hazar", 1000),
    ("sawa hazar", 1250),
    ("dedh hazar", 1500),
    ("paune do hazar", 1750),
    ("do hazar", 2000),
    ("dhai hazar", 2500),
    ("teen hazar", 3000),
    ("saadhe teen hazar", 3500),
    ("chaar hazar", 4000),
    ("paanch hazar", 5000),
    ("chheh hazar", 6000),
    ("saat hazar", 7000),
    ("aath hazar", 8000),
    ("das hazar", 10000),
    ("pandrah hazar", 15000),
    ("bees hazar", 20000),
    ("pachees hazar", 25000),
    ("pachaas hazar", 50000),
    ("ek lakh", 100000),
]

INDIAN_NUMBERS_HARD: list[tuple[str, int]] = [
    ("paune sau", 75),
    ("ek sau pachaas", 150),
    ("sawa do sau", 225),
    ("paune teen sau", 275),
    ("saadhe chaar sau", 450),
    ("paune paanch sau", 475),
    ("paanch sau pachaas", 550),
    ("saat sau pachaas", 750),
    ("ek hazar do sau", 1200),
    ("ek hazar paanch sau", 1500),
    ("sawa do hazar", 2250),
    ("do hazar chaar sau", 2400),
    ("paune teen hazar", 2750),
    ("saadhe chaar hazar", 4500),
    ("saadhe paanch hazar", 5500),
    ("barah hazar", 12000),
    ("dedh lakh", 150000),
    ("1.5k", 1500),
    ("2.5k", 2500),
    ("3.2k", 3200),
    ("7.5k", 7500),
    ("12k", 12000),
    ("1.2L", 120000),
]

DIGIT_AMOUNTS_SMALL = [49, 75, 99, 120, 149, 199, 239, 299, 349, 399, 450, 499, 550, 649, 799, 850, 999, 1150, 1250, 1499, 1800, 2100, 2450, 2999, 3200, 4200, 4800]
DIGIT_AMOUNTS_HIGH = [5000, 5500, 6500, 7500, 8200, 10000, 12500, 15000, 18000, 20000, 25000, 35000, 50000, 75000, 100000]

DATE_REFS = [
    ("aaj", "today"),
    ("today", "today"),
    ("kal", "tomorrow"),
    ("tomorrow", "tomorrow"),
    ("parso", "day_after_tomorrow"),
    ("pichle mahine", "last_month"),
    ("last month", "last_month"),
    ("is mahine", "this_month"),
    ("this month", "this_month"),
    ("is hafte", "this_week"),
    ("pichle hafte", "last_week"),
    ("friday ko", "friday"),
    ("monday ko", "monday"),
    ("1 tarikh ko", "1st_of_month"),
    ("5 tarikh ko", "5th_of_month"),
]

PAST_DATE_REFS = [
    ("aaj", "today"),
    ("kal", "yesterday"),
    ("yesterday", "yesterday"),
    ("parso", "2_days_ago"),
    ("pichle hafte", "last_week"),
    ("last week", "last_week"),
    ("is mahine", "this_month"),
    ("pichle mahine", "last_month"),
    ("last 7 days", "last_7_days"),
]

TIME_REFS = [
    ("subah", "morning"),
    ("morning", "morning"),
    ("dopahar", "afternoon"),
    ("shaam ko", "evening"),
    ("evening", "evening"),
    ("raat ko", "night"),
    ("9 baje", "09:00"),
    ("10 baje", "10:00"),
    ("6 baje", "18:00"),
    ("8 baje", "20:00"),
]

FILLERS_TRAIN = ["", "bhai ", "yaar ", "arey ", "zara ", "please ", "plz ", "ek kaam kar ", "sun ", "ji "]
FILLERS_ADV = ["", "dada ", "boss ", "guru ", "machha ", "bhidu ", "veere ", "arey boss ", "fatafat ", "turant ", "ek sec ", "sun na "]

ASR_TYPOS = {
    "bhej": ["bhj", "bhejj", "bhejh"],
    "bhejo": ["bhjo", "bejo", "bhejo"],
    "bhejna": ["bhjna", "bhejnaa", "bejna"],
    "paise": ["pese", "paisee", "paese"],
    "paisa": ["pesa", "paisaa"],
    "bijli": ["bijlee", "bijlii", "bijly"],
    "hazar": ["hazaar", "hjaar", "hzr"],
    "recharge": ["rechg", "rchg", "rechrge"],
    "balance": ["bal", "balnce", "blns"],
    "reminder": ["remndr", "remindr"],
    "cancel": ["cncl", "cancle"],
    "nahi": ["nhi", "nai", "naa"],
    "karo": ["kro", "krro"],
    "mera": ["mra", "mraa"],
    "rupay": ["rupye", "rs", "rup"],
    "check": ["chk", "chek"],
    "bill": ["bil", "bll"],
    "order": ["ordr", "oder"],
}


def render_amount(value: int, rng: random.Random, word_form: str | None = None, noisy: bool = False) -> str:
    """Render an INR amount in digits, currency-prefixed form, or Indian English/Hinglish words."""
    if word_form is not None:
        text = word_form
        if rng.random() < 0.45:
            text += " " + rng.choice(["rupay", "rupees", "rs", "ka"])
        return text
    style = rng.choice(["plain", "rs_prefix", "symbol", "comma", "suffix", "k_form"])
    if style == "comma" and value >= 1000:
        return f"₹{value:,}"
    if style == "rs_prefix":
        return f"{rng.choice(['Rs.', 'Rs', 'INR', 'rs'])} {value}"
    if style == "symbol":
        return f"₹{value}"
    if style == "suffix":
        return f"{value} {rng.choice(['rupay', 'rupees', 'rs', '/-', 'inr', 'ka'])}"
    if style == "k_form" and value >= 1000 and value % 500 == 0:
        val_k = value / 1000
        return f"{int(val_k)}k" if val_k.is_integer() else f"{val_k:.1f}k"
    return str(value)


def pick_amount(rng: random.Random, split: str, allow_high: bool = True) -> tuple[int, str]:
    """Return (numeric_value, rendered_surface_text)."""
    roll = rng.random()
    if split == "test_adversarial" and roll < 0.55:
        word, val = rng.choice(INDIAN_NUMBERS_HARD + INDIAN_NUMBERS_CORE)
        if not allow_high and val >= 5000:
            word, val = rng.choice([p for p in INDIAN_NUMBERS_CORE if p[1] < 5000])
        return val, render_amount(val, rng, word_form=word, noisy=True)
    if roll < 0.48:
        pool = INDIAN_NUMBERS_CORE if allow_high else [p for p in INDIAN_NUMBERS_CORE if p[1] < 5000]
        word, val = rng.choice(pool)
        return val, render_amount(val, rng, word_form=word)
    if allow_high and roll < 0.72:
        val = rng.choice(DIGIT_AMOUNTS_HIGH)
    else:
        val = rng.choice(DIGIT_AMOUNTS_SMALL)
    return val, render_amount(val, rng)


def apply_asr_noise(text: str, rng: random.Random, prob: float = 0.25) -> str:
    """Apply realistic phonetic spelling typos and ASR casing/punctuation artifacts."""
    tokens = text.split()
    out = []
    for tok in tokens:
        low = tok.lower().strip(",.?!")
        if low in ASR_TYPOS and rng.random() < prob:
            rep = rng.choice(ASR_TYPOS[low])
            out.append(rep)
        else:
            out.append(tok)
    res = " ".join(out)
    if rng.random() < 0.55:
        res = res.lower()
    if rng.random() < 0.25:
        res = res.replace(",", "").replace(".", "")
    return " ".join(res.split())


def make_wrong_indian_number(value: int | float, rng: random.Random) -> int:
    """Produce a plausible LLM misparse of an Indian number word."""
    candidates = []
    if value >= 1000:
        candidates.append(int(value // 10))
    if value == 1500:
        candidates.extend([150, 500, 1000])
    elif value == 250:
        candidates.extend([200, 2500, 500])
    elif value == 1750:
        candidates.extend([2000, 1500, 1250])
    elif value == 125:
        candidates.extend([100, 150, 1250])
    elif value == 1250:
        candidates.extend([125, 1500, 1000])
    candidates.extend([int(value + rng.choice([50, 100, 500])), max(10, int(value - rng.choice([50, 100, 500])))])
    candidates = [c for c in candidates if c > 0 and c != value]
    return rng.choice(candidates)
