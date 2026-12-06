"""Small hand-written lexicons used by the normaliser and the language tagger.

These are heuristics, not a language-ID model. They are deliberately small, human-readable and easy to extend.
Ambiguous words (to, do, me, or, so, the, is, in, a) are NOT in the Hindi list and so tag as English.
"""

from __future__ import annotations

# Common romanised Hindi words (lowercase, as typically typed in Hinglish).
HINDI_ROMAN: frozenset[str] = frozenset(
    """
    main mai mera meri mere mujhe mujhko hum hamara hamari hamare tum tumhara tumhari tumhare tu tera teri tere
    aap aapka aapki aapke aapko ap apka apki ye yeh woh wo vo yahan yaha wahan waha kaun kya kyun kyon kyu kaise
    kaisa kaisi kab kahan kaha kitna kitni kitne kidhar idhar udhar jab tab abhi ab phir fir kal aaj parso
    hai hain tha thi hoga hogi honge ho hu hun hoon raha rahi rahe rahein
    karna karo kar kiya kiye kari karenge karunga karungi karega karegi karte karta karti kijiye kijiyega
    jana jao jaa gaya gayi gaye jaunga jaungi jayega jayegi jaenge jaate jata jati
    aana aao aaya aayi aaye aunga aungi ayega aayega
    dena do_ diya diye dijiye dungi dunga dega degi denge
    lena lo_ liya liye lijiye lunga lungi lega legi lenge
    bolna bolo bola boli bole bataya batao bataiye batana bata
    dekhna dekho dekha dekhi dekhe dekhiye
    sunna suno suna suni sune sunao
    samajh samjha samjhi samjhe samajhna samjhao
    milna mila mili mile milega milegi milenge
    chahiye chahta chahti chahte chalo chalna chal chala chali chale chalega
    rakhna rakho rakha rakhi rakhe rakh
    bhejna bhejo bheja bheji bheje bhej bhejiye
    wapas vapas
    lagta lagti lagte lag laga lagi lage
    sakta sakti sakte
    nahi nahin nhi na naa mat
    haan han ji jee accha acha achha theek thik sahi galat bilkul zaroor zarur pakka
    aur ya lekin par magar kyunki kyonki isliye isiliye toh tho bhi hi bas sirf
    ka ki ke ko se mein me_ ne pe pehle pahle baad saath sath liye wala wali wale
    bahut bohot bahot thoda thodi thode zyada jyada kam jyaada kuch kuchh sab sabhi koi kisi har
    ek do_ teen char paanch panch chhe chhah saat aath nau das gyarah barah terah chaudah pandrah solah
    satrah atharah unnis bees tees chalis pachas saath sattar assi nabbe sau hazaar hazar lakh crore karod
    paisa paise rupaye rupaya rupay ghar kaam din raat subah shaam dopahar hafta mahina saal
    log aadmi aurat ladka ladki bacha bachche dost bhai behen behan didi papa mummy mama
    paani khana chai doodh sabzi roti dal chawal
    naam number_ pata dukaan bazaar bazar gaadi gadi bus_ station_ kaafi kaafi
    pyaar pyar dil dimag baat baatein sawaal jawab jawaab madad dhanyavaad shukriya namaste
    intezaar intzaar jaldi dheere dhire seedha seedhe
    mujhse tumse usse isse unse hamse unka unki unke uska uski uske iska iski iske
    wahi yahi kahi kabhi kabhi kuchh
    paas door upar neeche andar bahar aage peeche
    padhna padhai likhna likha likhi samay waqt
    sunao dikhao dikha dikhana
    hoon hota hoti hote hua hui hue
    pura poora puri adha aadha baje bajke bajey tak kitne ghante minute_ shuru
    mushkil aasan aasaan
    pehla pehli doosra doosri teesra
    """.split()
    # tokens ending in '_' above are placeholders for ambiguous English words and are filtered out here
)
HINDI_ROMAN = frozenset(w for w in HINDI_ROMAN if not w.endswith("_"))

# Devanagari spellings of English loanwords -> English (lowercase). These tag as English and
# map to their Latin spelling so "ऑफिस" and "office" score as the same word under script-insensitive scoring.
LOANWORDS_DEV: dict[str, str] = {
    "ऑफिस": "office", "ऑफ़िस": "office", "ऑफीस": "office", "मीटिंग": "meeting", "मिटिंग": "meeting",
    "कॉल": "call", "फोन": "phone", "फ़ोन": "phone", "मोबाइल": "mobile", "ईमेल": "email", "मेल": "mail",
    "ऑर्डर": "order", "पेमेंट": "payment", "अकाउंट": "account", "बैंक": "bank", "कार्ड": "card",
    "बिल": "bill", "टिकट": "ticket", "बुकिंग": "booking", "बुक": "book", "कैंसल": "cancel",
    "रिफंड": "refund", "डिलीवरी": "delivery", "एड्रेस": "address", "पासवर्ड": "password",
    "ओटीपी": "otp", "वेरिफिकेशन": "verification", "कन्फर्म": "confirm", "कंफर्म": "confirm",
    "प्रॉब्लम": "problem", "सॉरी": "sorry", "थैंक्यू": "thankyou", "प्लीज": "please", "प्लीज़": "please",
    "टाइम": "time", "डेट": "date", "शेड्यूल": "schedule", "रिपोर्ट": "report", "प्रोजेक्ट": "project",
    "टीम": "team", "मैनेजर": "manager", "क्लाइंट": "client", "कस्टमर": "customer", "सर्विस": "service",
    "सपोर्ट": "support", "कंपनी": "company", "कम्पनी": "company", "इंटरव्यू": "interview",
    "रिज्यूमे": "resume", "सैलरी": "salary", "ऑनलाइन": "online", "ऑफलाइन": "offline",
    "वीडियो": "video", "ऑडियो": "audio", "मैसेज": "message", "व्हाट्सएप": "whatsapp", "लिंक": "link",
    "डाउनलोड": "download", "अपडेट": "update", "इंटरनेट": "internet", "नेटवर्क": "network",
    "रिचार्ज": "recharge", "प्लान": "plan", "ऑफर": "offer", "डिस्काउंट": "discount", "सेल": "sale",
    "शॉपिंग": "shopping", "ऐप": "app", "एप": "app", "वेबसाइट": "website", "लॉगिन": "login",
    "स्टेशन": "station", "बस": "bus", "ट्रेन": "train", "फ्लाइट": "flight", "होटल": "hotel",
    "रेस्टोरेंट": "restaurant", "डॉक्टर": "doctor", "हॉस्पिटल": "hospital", "स्कूल": "school",
    "कॉलेज": "college", "एग्जाम": "exam", "एक्ज़ाम": "exam", "रिजल्ट": "result", "सेंटर": "center",
    "पार्टी": "party", "बजट": "budget", "लोन": "loan", "इंश्योरेंस": "insurance", "ईएमआई": "emi",
    "नंबर": "number", "नम्बर": "number", "कैश": "cash", "चेक": "check", "ऑटो": "auto", "टैक्सी": "taxi",
    "कैब": "cab", "ट्रैफिक": "traffic", "पार्किंग": "parking", "सिग्नल": "signal", "कनेक्शन": "connection",
    "वाईफाई": "wifi", "लैपटॉप": "laptop", "कंप्यूटर": "computer", "चार्जर": "charger", "बैटरी": "battery",
}

# Variant spellings of romanised Hindi mapped to one canonical spelling (applied before the phonetic key).
ROMAN_VARIANTS: dict[str, str] = {
    "okay": "ok", "oke": "ok",
    "nahin": "nahi", "nhi": "nahi", "nahee": "nahi", "nai": "nahi",
    "mein": "men", "mei": "men",
    "mai": "main", "mey": "men",
    "hei": "hai", "hain": "hain", "hein": "hain", "hen": "hain",
    "kyun": "kyon", "kyu": "kyon", "kyunki": "kyonki",
    "accha": "acha", "achha": "acha", "ache": "ache",
    "theek": "thik", "thek": "thik",
    "jyada": "zyada", "jyaada": "zyada", "zyaada": "zyada",
    "bohot": "bahut", "bahot": "bahut", "boht": "bahut",
    "kuchh": "kuch", "kuchch": "kuch",
    "vapas": "wapas", "waapas": "wapas",
    "gadi": "gaadi", "pyar": "pyaar",
    "ji": "ji", "jee": "ji",
    "han": "haan",
    "intzaar": "intezaar",
}

# Number words (Hindi romanised and English) -> digits, used ONLY by the entity/number metric.
NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "shunya": "0", "ek": "1", "one": "1", "do": "2", "two": "2", "teen": "3", "three": "3",
    "char": "4", "four": "4", "paanch": "5", "panch": "5", "five": "5", "chhe": "6", "chhah": "6", "six": "6",
    "saat": "7", "seven": "7", "aath": "8", "eight": "8", "nau": "9", "nine": "9", "das": "10", "ten": "10",
    "gyarah": "11", "eleven": "11", "barah": "12", "twelve": "12", "terah": "13", "thirteen": "13",
    "chaudah": "14", "fourteen": "14", "pandrah": "15", "fifteen": "15", "solah": "16", "sixteen": "16",
    "satrah": "17", "seventeen": "17", "atharah": "18", "eighteen": "18", "unnis": "19", "nineteen": "19",
    "bees": "20", "twenty": "20", "tees": "30", "thirty": "30", "chalis": "40", "forty": "40",
    "pachas": "50", "fifty": "50", "saath": "60", "sixty": "60", "sattar": "70", "seventy": "70",
    "assi": "80", "eighty": "80", "nabbe": "90", "ninety": "90", "sau": "100", "hundred": "100",
    "hazaar": "1000", "hazar": "1000", "thousand": "1000", "lakh": "100000", "crore": "10000000",
}
