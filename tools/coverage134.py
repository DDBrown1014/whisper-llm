"""An offline, abstaining bilingual attribute check, given a named subject.

The recognizer takes no card, topic, pair id, label, or expected count.
Scoring belongs to audit134. This small lexicon cannot verify factual claims.
"""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Request:
    fields: frozenset
    uncertain: bool


def clean(value, lang):
    if not isinstance(value, str) or lang not in ("en", "tw"):
        raise ValueError("question or language")
    s = unicodedata.normalize("NFKC", value).casefold().replace("’", "'")
    if lang == "tw":
        return re.sub(r"\s", "", s).replace("台", "臺")
    return " ".join(s.split())


# Expressions operate on text with the name masked. A named card's field
# inventory plays no role until after the request has been parsed.
TW = {
    "height": r"高度|身高|多[麼麽]?高|高[度達有約是為共了總計大概]*幾|高.{0,6}(?:公尺|米)|幾(?:米|公尺)|多少公尺|有多高|總高|海拔",
    "above_floors": r"地[面表]?以?上|地[面表]層|地表[外高]|高[於出]地[面表]|樓上.{0,5}層|在地面之上",
    "below_floors": r"地下|地[面表]以?下|地[面表]之下|低於地[面表]|地底|樓下.{0,5}層",
    "city": r"縣市|城市|哪(?:一)?(?:個|座)?(?:縣|市(?!區|轄))|什麼[縣市]|[縣市]名|[市縣]別|哪裡的市",
    "district": r"行政區|城區|市轄區|鄉鎮|鄉區|區名|轄區|區別|哪(?:一)?(?:個|座)?(?:區|鄉|鎮)|什麼(?:區|鄉|鎮)|(?:與|和|、|及)(?:區|鄉|鎮)(?:[呢呀嗎?]|$)",
    "founding_year": r"創(?:立|建|設|辦|館|始)|設立|成立|建館|建立|初建|建於|建造年份|開[館園幕]那?年|落成前的.*創",
    "former_use": r"用途|作什麼用|做什麼用|拿來|[用當]來|用[作做於]|原[本先來].{0,8}(?:做|作|用|幹|什麼|當)|過去.{0,9}(?:做|作|使用|當|是什麼)|(?:從前|以前|早年|最早|當初).{0,8}(?:做|作|用|幹|當|是什麼)|改建前.{0,6}(?:是|用)|曾經?(?:被)?(?:用|當|作為)|[由從]什麼(?:建築|地方)?改[為建造]",
    "landmark": r"地標|象徵|必看|著名景(?:點|觀)|[標代]誌|標[示志]|代表(?:性)?.{0,5}(?:景|石|名|建|東西)|招牌|有名的(?:景|石|地)|以什麼(?:景|建|地)",
    "predecessor": r"前身|舊[稱名]|前[稱名]|原[稱名]|[早之以從]前.{0,8}(?:叫|稱|名字|名稱)|原(?:先|本|來)?.{0,6}(?:叫|稱|名字|名稱)|曾(?:經)?[叫稱]|改名之前|最早.{0,6}(?:叫|名字|稱)",
    "builder": r"誰|哪(?:些|一?個|一?批|一?群|國|一?方).{0,4}(?:人|國家|民族|團體|建造|興建)|[興修營建][建築造]者|建造[方人]|興建單位|承建|建商|施工方|何人|什麼人|何國|哪一?國",
    "start_year": r"動工|開工|起造|起建|始建|開建|破土|開工日|開[始啟].{0,6}(?:施|建|蓋|興|造|修)|(?:興建|工程|建造|施工|修建|建築).{0,7}(?:起始|啟動|展開|[開起]始|起頭)|何時施工|幾年[開起]建|始[於建]|著手.{0,5}(?:建|蓋)",
    "river": r"河[道川流]?|溪[流水]?|水系|哪(?:一)?(?:股|道|條|個)水",
    "rock": r"岩|石[頭材質塊種]|什麼石|石灰石|哪(?:一)?種石|地質組成",
    "formation": r"成因|成形原因|形成(?:的)?(?:原因|過程|機制|方式)|如何.{0,10}(?:形|造|成|來)|怎[樣麼].{0,10}(?:形|造|成|來|出現|產生)|(?:什麼|何種|哪.{0,3}種).{0,5}(?:力|作用|過程|原因|造成|導致|讓|機制|導成)|為什麼|由來|如何[造形]成|怎麼來的",
    "fee": r"收費|費用|票[價錢]|門票|多少錢|花費|入[場園館]券|要幾元|票要|票多少|免費",
    "hours": r"開放|開閉|開[門館園]時間|營[業運]|幾點|閉[門館園]|時段|休[園館]|參觀時間|開到|何時開門",
    "address": r"地址|路名|街(?:道|名)|門牌|什麼路|哪.{0,3}路|幾號|[詳確]細位置|通訊處",
    "completion_year": r"完[工成]|竣工|落成|建[成好畢]|蓋[好完]|建造完成|施工結束|造好|興建完成",
}

EN = {
    "height": r"height|tall|how high|met(?:re|er)s?(?: high)?|elevation|how far up",
    "above_floors": r"above(?: the)?(?: ground| street| surface| grade| earth)?|over ground|upper (?:levels?|floors?|storeys?)|upstairs|from ground level up|aboveground",
    "below_floors": r"below|beneath|underground|under(?: the)? (?:ground|street|surface|earth)|basements?|lower (?:levels?|floors?|storeys?)|subterranean|downstairs",
    "city": r"cities|city|county|counties|municipalit(?:y|ies)|urban area",
    "district": r"districts?|township|borough|neighbou?rhood|subdistrict|ward|administrative (?:area|division|zone)|town",
    "founding_year": r"found(?:ed|ing|ation)|establish(?:ed|ment|ing)|first built|creation|creat(?:ed|ion)|set up|inception|came into (?:being|existence)|opened|inaugurat(?:ed|ion)|originated",
    "former_use": r"used (?:for|as|to be|to do)|us(?:e|age) (?:before|in|of|back|originally)|(?:former|earlier|previous|original|old|past|initial|prior) (?:role|function|purpose|use|usage|job)|serv(?:e|ed|ing) as|purpose|function|once (?:a|was|used)|used originally|originally (?:for|used|house|did|served)|originally|use[ds]? in the past|what was .* before|what did .* (?:do|serve|house)|what .* (?:for|once used) *$",
    "landmark": r"landmarks?|attraction|sights?|feature|iconic|icon|symbol|monument|famous|best known for|recogniz(?:ed|able)|signature|emblem|(?:well|best) known|symboli[sz]es|stands out",
    "predecessor": r"predecessors?|(?:former|previous|old|earlier|original|first|prior) (?:name|title)|(?:used to be |originally |first |once |formerly |previously |was |then )?(?:called|named|known as)|prece(?:de[ds]?|ding)|came before|went by|name before|existed before|before it was|formerly",
    "builder": r"who(?:m|se)?|builders?|by (?:which|what)|built by|(?:nation|country|people|group|power|team|company|party) (?:built|constructed|erected|started|began)|responsible for (?:its |the )?(?:construction|building|erection)|constructor",
    "start_year": r"(?:began|begin(?:ning)?|start(?:ed|ing)?|commenc(?:e|ed|ement|ing)|launch(?:ed)?|initiat(?:ed|ion)|started on|initiate).{0,35}(?:buil[dt]|work|erect|construct|project|develop)|(?:work|building|construction|project|build|development).{0,35}(?:began|begin(?:ning)?|start(?:ed|ing)?|commenc(?:e|ed|ement|ing)|get underway|kick off|under way|underway)|ground ?breaking|(?:broke|break|broken) ground|ground (?:was )?broken|starting year",
    "river": r"river|stream|waterway|creek|watercourse|body of water|flowing water",
    "rock": r"rocks?|bedrock|stones?|mineral|geological material|limestone|marble|sandstone",
    "formation": r"(?:how|why) .{0,65}(?:formed|form|came to be|come (?:about|to be)|created|carved|made|took shape|develop|originat|aris|come into existence)|(?:cause|process|force|mechanism|reason|phenomenon|event|erosion|action|led to|resulted in|caused)|what (?:formed|created|carved)|how did .* get (?:there|here)|formation",
    "fee": r"fee[s]?|tickets?|admission|costs?|pric(?:e|ing)|charge[ds]?|free|pay|paid|how much",
    "hours": r"hours?|opening times?|closing|open(?:s)?|close[ds]?|schedule|time of day|times? (?:can|do|are|is)|visiting time",
    "address": r"address|streets?|avenue|boulevard|road|postal|postcode|zip code|house number|coordinates",
    "completion_year": r"complet(?:ed|ion|e|ing)|finish(?:ed|ing)?|done|ended|wrapped up|fully built|built by what year|ready for use",
}

FIELDS = frozenset(TW)
if FIELDS != frozenset(EN):
    raise RuntimeError("inconsistent languages")


def match_fields(s, lang):
    if lang == "en":
        f = {key for key, expr in EN.items() if re.search(r"\b(?:" + expr + r")\b", s)}
        year = re.search(r"\b(?:when|year|date|time|how long ago)\b", s)
        if year and "originally" in s and not re.search(r"\b(?:use|used|purpose|function|serve)\b", s):
            f.discard("former_use")
        if "predecessor" in f and re.search(r"\b(?:called|named|name|known as|predecessor)\b", s):
            if not re.search(r"\b(?:use|purpose|function|serve|used for|used as)\b", s):
                f.discard("former_use")
        if "former_use" in f and not re.search(r"\b(?:called|named|name|known as|predecessor)\b", s):
            f.discard("predecessor")
        if re.search(r"\b(?:rock|stone) formation\b", s) and "landmark" in f and "how" not in s:
            f -= {"formation", "rock"}
        if "formation" in f and "created" in s and not year:
            f.discard("founding_year")
        if "formation" in f and "river" in f and not re.search(
                r"\b(how|why|process|cause|reason|what formed|force)\b", s):
            f.discard("formation")
        if "builder" in f and not year:
            f -= {"start_year", "founding_year", "completion_year"}
        if year and "start_year" not in f and re.search(r"\b(?:first|originally) built\b", s):
            f.discard("former_use")
        if "address" in f and re.search(r"street level", s) and "address" not in s:
            f.discard("address")
        if "hours" in f and re.search(r"\b(?:opening year|first open|what year|which year)\b", s):
            if not re.search(r"\b(?:hours?|closing|times?)\b", s):
                f.discard("hours")
                if re.search(r"\b(?:first open|opening year|open)\b", s):
                    f.add("founding_year")
        if re.search(r"\b(?:above|upper)\b", s) and not re.search(
                r"\b(?:floors?|storeys?|stories|story|storey|levels?|basements?)\b", s):
            f.discard("above_floors")
        if "builder" in f and "who" not in s and re.search(r"\bbuilt by what year\b", s):
            f.discard("builder")
        if "builder" in f and re.search(r"\bwho(?:se|m)?\b", s) and not re.search(
                r"\b(?:buil\w*|construct\w*|erect\w*|put|rais\w*|establish\w*|made|responsible|found\w*|creat\w*|work)\b", s):
            f.discard("builder")
    else:
        f = {key for key, expr in TW.items() if re.search(expr, s)}
        year = re.search(r"何時|哪時|什麼時候|[年月日]|什麼時", s)
        if "predecessor" in f and re.search(r"名字|名[字稱]|叫|舊稱|原稱|曾稱|原名|前身", s):
            if not re.search(r"用途|做什麼|作什麼|用[作來於]|當作", s):
                f.discard("former_use")
        if "landmark" in f and re.search(r"地標|象徵", s) and not re.search(r"岩[性種]|石質|岩石種類", s):
            f.discard("rock")
        if "builder" in f and not year:
            f -= {"start_year", "founding_year", "completion_year"}
        if "start_year" in f and not re.search(r"創|成立|設立|建館", s):
            f.discard("founding_year")
        if "completion_year" in f and not re.search(r"創|成立|設立|建館", s):
            f.discard("founding_year")
        if "formation" in f and "河" in s and not re.search(r"如何|怎麼|原因|過程|作用|成因|力量|機制", s):
            f.discard("formation")
        if "formation" in f and not re.search(r"何時|幾年|哪年|哪一年|創立", s):
            f.discard("founding_year")
        if re.search(r"地上.{0,2}(?:和|與|及|、)下|地上下", s):
            f.add("below_floors")
    return f


def parse(text, lang, name):
    s, alias = clean(text, lang), clean(name, lang)
    if not alias or not s or len(s) > 400:
        return Request(frozenset(), True)
    p = re.escape(alias)
    if lang == "en":
        p = r"(?<!\w)" + p + r"(?!\w)"
    s, count = re.subn(p, "§", s)
    if count != 1:
        return Request(frozenset(), True)
    if lang == "en":
        s = re.sub(r"[-‐–.,:;?!/]", " ", s)
        s = " ".join(s.split())
        join = r"\b(?:and|also|plus|as well as)\b"
        ask = r"\b(?:what|why|who|how|which|where|when|whether)\b"
        unknown = (r"\b(?:parking|architects?|tickets? available|how to get|closest|nearest|length|deep|depth|"
                   r"wide|width|area in|age|how old|phone|directions?|route|distance|far from|"
                   r"population|opening date|designer|designed|visitors?|capacity|rank|oldest|owner)\b")
    else:
        join = r"、|還有|以及|並且|另外|再問|[和與及跟也]"
        ask = r"什麼|[哪幾誰]|多少|何時|何地|如何|怎[樣麼]|多高|為何"
        unknown = r"怎麼去|怎麼到|設計|建築師|幾歲|多深|深度|多長|長度|寬度|最早的|排名|電話|停車|人數|路線|面積|交通|車站|所有[權者]"
    fields = set()
    uncertain = bool(re.search(unknown, s))
    for part in re.split(join, s):
        found = match_fields(part, lang)
        fields.update(found)
        if not found and re.search(ask, part):
            uncertain = True
    # Shared modifiers can span a conjunction, e.g. above and below ground.
    if not fields or len(fields) == 1:
        fields.update(match_fields(s, lang))
    return Request(frozenset(fields), uncertain or not fields)


def score(request, available):
    if not set(available) <= FIELDS:
        raise ValueError("unexpected card field")
    if request.fields - set(available):
        return -1
    return 0 if request.uncertain or not request.fields else 1
