"""High-precision negative checks for simple, already proposed travel facts.

No name recognition. No inference of support from the lack of a veto.
Only the candidate card schema and utterance are available to the checker.
"""
import re
from .coverage134 import clean, match_fields, FIELDS


# A building's height, a construction year or a named river does not usually
# support a requested comparison, subpart, history or measurement of another object.
ZH_LIMITS = {
    "comparison": (
        r"排行|排名|名次|名列|排[在第名行序]|全球|全[國市縣臺區世界]|[世各]界第|第[幾多少數]|"
        r"第[一二三四五六七八九十\d]+(?:[高低大小名座棟位個長]|層|樓)|"
        r"勝過|超過|不如|輸給|[高低大小多長短少]出|[相差多]差|相差|[高低早晚快慢]了多少|"
        r"(?:跟|和|與|拿).{0,15}(?:相比|比較|哪個更|哪一?個[高大早])|"
        r"比.{1,14}(?:高|長|大|早|低|厚|多|晚)|最多人|最高的[樓塔建]|"
        r"幾倍|占比|佔比|百分[比之]|比例|差[幾多]|[第排]幾|數一數二"),
    "time": (
        r"幾月|幾號|幾日|幾點|哪一?[月天日]|什麼[月日]|哪一?個月份|月份|日期|月日|星期|"
        r"多[久長]時間|歷時|總共花|花了|費時|經過幾年|隔了|經歷|工期|耗時|歷經|"
        r"幾年(?:前|後|了|才|完成)|過了幾年|[至到]今|多少年|多久|幾歲|年紀|多老|"
        r"週年|周年|朝代|[哪幾]個世紀|哪個年代|哪一任|何時改|改[名建制]|重[修建整]|曾[屬搬]|"
        r"變更|翻[修改建]|修[繕復]|停用|廢[棄止]|開幕|遷[到移]|前一[年天]|隔年|翌年|"
        r"動工[前後]|完工[前後]|興建[前後]|成立[前後]|創立[前後]|同[一]?年|早於|晚於"),
    "place": (
        r"哪個里|哪一?里|路口|哪[一個]*[站村]([呢嗎?]|$)|[街村]道|巷|路段|門牌|地址|"
        r"幾號出口|座標|經緯|精確位置|確切位置|[哪那]一?側|[哪那]一?邊|[東西南北]邊|"
        r"面向|方向|方位|[東西南北]側|[東西南北]部|位在.{0,8}(?:哪一?帶|哪一?段)|"
        r"距離|離.{0,13}(?:多|遠|近|幾)|多遠|幾公里|相隔|附近|鄰[近接]|接壤|"
        r"旁邊|隔壁|沿途|隔著|最近的|怎麼[走到搭去]|公車|地鐵|捷運|車站|交通|搭車|"
        r"入口|出口|停車|地標.{0,8}(?:哪裡|哪兒|所在|放在|位(?:於|置))|"
        r"(?:河|溪).{0,10}(?:流[向到經]|上游|下游|源頭|發源|注入|出海)|"
        r"(?:縣市|行政區|城[市鎮]|鄉鎮|這[市區縣]).{0,8}(?:人口|面積|歷史|市長|以前|原來|舊名|代表|管轄|有多|有幾|成立)"),
    "detail": (
        r"有多寬|寬[度窄]|多深|深度|有多長|長度|厚度|深[幾多]|流速|水量|水[深質位溫]|"
        r"面積|坪數|體積|周長|尺寸|英[呎尺]|公噸|重量|結構|總共多少人|人口|幾個人|"
        r"顏色|色[澤彩]|[軟硬]度|成分|礦物|岩層|產地|稀有|看起來像|形狀|建材|"
        r"樓[板梯]|電梯|高度限制|每[一個]?層|單層|層高|樓高.{0,5}平均|頂[端樓層]|塔[頂尖]|"
        r"天線|觀[景光]臺|地下[室層].{0,9}(?:多高|多深|做什麼|用途|什麼用|用來|高度)|"
        r"店[家舖面]|商店|餐廳|遊客|容納|樓層.{0,10}(?:什麼用|用途)|在幾樓|"
        r"預算|造價|成本|價[錢格]|誰出錢|花多少|多少錢|門票|票價|費用|開放|"
        r"魚|鳥[類種]|動物|生物|植物|生態|特產|附近景點|由誰命名|命名[原因由]|"
        r"意[義思]|象徵什麼|傳說|典故|為[何什].{0,8}(?:叫|取名|稱為|成為|建立|建造)|"
        r"管理|經營|負責人|設計|建築師|工程師|工人|出資|投資|創辦人|名字是誰|"
        r"國籍|所有[者人權]|現在.{0,6}(?:用途|使用|用[來作]|做什麼|當什麼)|居民"),
}
EN_LIMITS = {
    "comparison": (
        r"rank(?:ed|s|ing)?|worldwide|nationally|top \d+|compared?|comparisons?|difference|ratio|"
        r"tallest|highest|oldest|deepest|biggest|longest|largest|smallest|higher|taller|"
        r"wider|earlier|later|older|more than|than|how much (?:lower|more|less)|"
        r"twice|times as|percentage|proportion|share of|in the world|nationwide"),
    "time": (
        r"month|day|exact date|calendar date|which date|what date|what time of day|which week|"
        r"how (?:long|old|many years|many months|many days|much time)|years? (?:ago|later|earlier|since|apart)|"
        r"duration|time taken|age of|anniversar(?:y|ies)|century|decade|dynasty|era|reign|"
        r"rebuilt|rebuild|renovat\w*|restor\w*|repaired|moved|changed|relocat\w*|renam\w*|"
        r"replac\w*|abandoned|stop(?:ped)?|closed|demolish\w*|take to|how soon|"
        r"after|(?:just|year|years|long) before|same year|during|until|since when|how recently|"
        r"prior to construction|when did .* become|when did .* used? to|last used"),
    "place": (
        r"address|postal|post ?code|zip|street address|road|avenue|block|suburb|village|lane|corner|"
        r"intersect\w*|coordinates?|longitude|latitude|exact(?:ly)? where|where exactly|which part|which side|"
        r"east\w*|west\w*|south\w*|north\w*|upstream|downstream|distance|far|nearest|closest|nearby|"
        r"close to|next to|beside|across from|between|border\w*|adjacent|surround\w*|direction|faces?|facing|"
        r"buses|bus|station|metro|trains?|subway|transport\w*|parking|entrance|exit|how (?:can|do) (?:we|i) get|"
        r"mouth|source of (?:the |that |this )?(?:river|stream)|(?:river|stream) .{0,12}(?:flow|start|end|rise|empty|source|originate)\w*|"
        r"where (?:is|was|can).{0,18}(?:landmark|statue|feature|monument)|"
        r"(?:city|district|county|township).{0,20}(?:old name|original name|founded|famous|population|area)"),
    "detail": (
        r"width|wide|depth|deep|length|thickness|size|dimensions|tall is (?:a|one|each)|"
        r"feet|inches|miles|square|surface area|weight|volume|speed|flow rate|temperature|quality|"
        r"colou?rs?|hue|hard\w*|texture|composition|minerals?|chemic\w*|building materials?|shape|looks? like|"
        r"ceiling|antenna|spire|roof|deck|platform|lift|elevators?|stair\w*|apartments?|shops?|"
        r"restaurant|offices?|cars?|businesses|per floor|each (?:floor|level|storey|story)|"
        r"(?:what|which) (?:floor|level|storey|story)|(?:floors?|basement|levels?).{0,9}(?:used|for|house|serve)|"
        r"employees?|workers?|population|residents?|tourist\w*|visitors?|capacity|customers?|passengers?|"
        r"how much|prices?|costs?|budget|money|tickets?|fees?|hours?|architects?|engineers?|"
        r"design\w*|named (?:by|after)|name mean|meaning|symboli[sz]e\w*|origin of (?:the |its )?name|"
        r"why (?:was|did|is).{0,25}(?:called|named|buil[dt]|establish|found|famous|landmark)|"
        r"fund\w*|financ\w*|paid|ordered|commission\w*|owners?|owns?|partners?|nationality|mayor|"
        r"manage\w*|operate\w*|who runs?|control\w*|headquarters|who named|who chose|"
        r"current (?:use|function|role)|used for (?:now|today)|wildlife|animals?|birds?|fish|plants?|species"),
}


def inspect(text, lang, available):
    """Return (clear field mismatch, detail cue). Missing cues never certify truth."""
    a = frozenset(available)
    if not a or not a <= FIELDS:
        raise ValueError("unknown inventory")
    s = clean(text, lang)
    if not s or len(s) > 400:
        raise ValueError("empty or excessively long question")
    if lang == "en":
        s = " ".join(re.sub(r"[-‐–.,:;?!/]", " ", s).split())
        patterns = EN_LIMITS
    else:
        patterns = ZH_LIMITS
    seen = match_fields(s, lang)
    # These words can describe parts of the subject rather than the request.
    if "formation" in a and ("river" in seen or "rock" in seen):
        seen -= {"former_use", "landmark", "founding_year"}
    if "builder" in a and "predecessor" in seen:
        seen.discard("former_use")
    if "former_use" in a:
        seen.discard("predecessor")
    if "founding_year" in a:
        seen.discard("start_year")
    if "start_year" in a:
        seen.discard("founding_year")
    missing = bool(seen - a and not seen & a)
    detail = None
    for name, pattern in patterns.items():
        if lang == "en":
            pattern = r"\b(?:" + pattern + r")\b"
        if re.search(pattern, s):
            detail = name
            break
    return missing, detail
