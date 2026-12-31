"""
国家清单与四大 AI 调研维度定义。

12 个目标国家：
  中国、美国、俄罗斯、日本、英国、法国、奥地利、肯尼亚、印度、土耳其、印度尼西亚、阿联酋

4 个核心关注维度：
  1. AI安全（治理、监管、安全评测、红队与风险控制）
  2. AI国防应用（军事智能化、自主武器、国防采购与战略）
  3. AI民生就业（就业替代与新增、技能再培训、教育与公共民生服务）
  4. AI建设（算力中心、芯片与大模型基础设施、能源保障与国家AI投资）
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FocusDimension:
    key: str
    label: str
    description: str
    keywords: tuple[str, ...]


@dataclass(frozen=True)
class CountryProfile:
    code: str
    name: str
    en_name: str
    region: str
    aliases: tuple[str, ...]
    local_name: str
    languages: tuple[str, ...]
    media_domains: tuple[str, ...]


FOCUS_DIMENSIONS: tuple[FocusDimension, ...] = (
    FocusDimension(
        key="ai_safety",
        label="AI安全",
        description="AI安全评测、监管法规、治理框架、深度伪造与内容安全、跨境出口与风险控制",
        keywords=("安全", "治理", "监管", "合规", "风险", "法案", "伦理", "safety", "governance", "regulation"),
    ),
    FocusDimension(
        key="ai_defense",
        label="AI国防应用",
        description="AI在国防与军事领域的应用、无人/自主系统、情报侦察、国防采购与军事AI原则",
        keywords=("国防", "军事", "军队", "武器", "无人机", "作战", "defense", "defence", "military"),
    ),
    FocusDimension(
        key="ai_employment",
        label="AI民生就业",
        description="AI对就业市场与岗位结构的冲击、裁员与新增岗位、技能再培训、教育医疗等民生影响",
        keywords=("民生", "就业", "岗位", "裁员", "劳动力", "工资", "培训", "教育", "jobs", "employment", "workforce"),
    ),
    FocusDimension(
        key="ai_infrastructure",
        label="AI建设",
        description="AI算力基础设施、数据中心、芯片与半导体、主权大模型、能源电力与国家级AI投资计划",
        keywords=("建设", "算力", "基建", "基础设施", "数据中心", "芯片", "投资", "大模型", "infrastructure", "compute", "data center"),
    ),
)

DIMENSION_BY_KEY: dict[str, FocusDimension] = {d.key: d for d in FOCUS_DIMENSIONS}
DIMENSION_LABELS: tuple[str, ...] = tuple(d.label for d in FOCUS_DIMENSIONS)

COUNTRIES: tuple[CountryProfile, ...] = (
    CountryProfile(
        code="CN",
        name="中国",
        en_name="China",
        region="东亚",
        aliases=("中国", "China", "PRC", "中方"),
        local_name="中国",
        languages=("zh",),
        media_domains=("news.cn", "xinhuanet.com", "people.com.cn", "cctv.com", "thepaper.cn", "chinanews.com.cn"),
    ),
    CountryProfile(
        code="US",
        name="美国",
        en_name="United States",
        region="北美",
        aliases=("美国", "United States", "USA", "U.S.", "美方"),
        local_name='("United States" OR "U.S." OR US)',
        languages=("en",),
        media_domains=("apnews.com", "npr.org", "nytimes.com", "cnn.com", "washingtonpost.com", "cnbc.com"),
    ),
    CountryProfile(
        code="RU",
        name="俄罗斯",
        en_name="Russia",
        region="欧亚",
        aliases=("俄罗斯", "俄国", "Russia", "俄方"),
        local_name="России",
        languages=("ru",),
        media_domains=("tass.ru", "ria.ru", "kommersant.ru", "rbc.ru", "vedomosti.ru"),
    ),
    CountryProfile(
        code="JP",
        name="日本",
        en_name="Japan",
        region="东亚",
        aliases=("日本", "Japan", "日方"),
        local_name="日本",
        languages=("ja",),
        media_domains=("nhk.or.jp", "nhk.jp", "nikkei.com", "asahi.com", "yomiuri.co.jp", "mainichi.jp"),
    ),
    CountryProfile(
        code="GB",
        name="英国",
        en_name="United Kingdom",
        region="欧洲",
        aliases=("英国", "United Kingdom", "UK", "Britain", "英方"),
        local_name="(UK OR Britain)",
        languages=("en",),
        media_domains=("bbc.co.uk", "bbc.com", "theguardian.com", "ft.com", "news.sky.com", "telegraph.co.uk"),
    ),
    CountryProfile(
        code="FR",
        name="法国",
        en_name="France",
        region="欧洲",
        aliases=("法国", "France", "法方"),
        local_name="France",
        languages=("fr",),
        media_domains=("lemonde.fr", "franceinfo.fr", "francetvinfo.fr", "lefigaro.fr", "lesechos.fr", "france24.com"),
    ),
    CountryProfile(
        code="AT",
        name="奥地利",
        en_name="Austria",
        region="欧洲",
        aliases=("奥地利", "Austria", "维也纳"),
        local_name="Österreich",
        languages=("de",),
        media_domains=("orf.at", "derstandard.at", "diepresse.com", "kurier.at", "kleinezeitung.at"),
    ),
    CountryProfile(
        code="KE",
        name="肯尼亚",
        en_name="Kenya",
        region="非洲",
        aliases=("肯尼亚", "Kenya", "内罗毕"),
        local_name="Kenya",
        languages=("sw", "en"),
        media_domains=("taifaleo.nation.co.ke", "standardmedia.co.ke", "businessdailyafrica.com", "kbc.co.ke", "citizen.digital"),
    ),
    CountryProfile(
        code="IN",
        name="印度",
        en_name="India",
        region="南亚",
        aliases=("印度", "India", "印方"),
        local_name="भारत",
        languages=("hi",),
        media_domains=("jagran.com", "bhaskar.com", "amarujala.com", "aajtak.in", "livehindustan.com"),
    ),
    CountryProfile(
        code="TR",
        name="土耳其",
        en_name="Turkey",
        region="西亚/欧亚",
        aliases=("土耳其", "Turkey", "Türkiye", "Turkiye"),
        local_name="Türkiye",
        languages=("tr",),
        media_domains=("aa.com.tr", "trthaber.com", "hurriyet.com.tr", "milliyet.com.tr", "ntv.com.tr"),
    ),
    CountryProfile(
        code="ID",
        name="印度尼西亚",
        en_name="Indonesia",
        region="东南亚",
        aliases=("印度尼西亚", "印尼", "Indonesia"),
        local_name="Indonesia",
        languages=("id",),
        media_domains=("antaranews.com", "kompas.com", "tempo.co", "detik.com", "republika.co.id"),
    ),
    CountryProfile(
        code="AE",
        name="阿联酋",
        en_name="United Arab Emirates",
        region="中东",
        aliases=("阿联酋", "阿拉伯联合酋长国", "UAE", "United Arab Emirates", "阿布扎比", "迪拜"),
        local_name="الإمارات",
        languages=("ar",),
        media_domains=("wam.ae", "albayan.ae", "alkhaleej.ae", "emaratalyoum.com", "aletihad.ae"),
    ),
)

COUNTRY_BY_NAME: dict[str, CountryProfile] = {c.name: c for c in COUNTRIES}
ALL_COUNTRY_NAMES: list[str] = [c.name for c in COUNTRIES]


def match_country(raw: str) -> str | None:
    """把用户输入或模型输出的国家名映射到 12 国标准中文名。"""
    text = (raw or "").strip()
    if not text:
        return None
    low = text.lower()
    for c in COUNTRIES:
        if text == c.name or low == c.code.lower() or low == c.en_name.lower():
            return c.name
        for alias in c.aliases:
            if low == alias.lower():
                return c.name
    return None


def detect_countries(question: str) -> list[str]:
    """从问题文本中识别提到的国家，顺序按 COUNTRIES 固定排列。"""
    q_low = (question or "").lower()
    found: list[str] = []
    for c in COUNTRIES:
        if any(alias.lower() in q_low for alias in c.aliases):
            found.append(c.name)
    return found


def detect_focus_keys(question: str) -> list[str]:
    """从问题文本中识别关注维度；都没单独点名时返回全部 4 个核心维度。"""
    q_low = (question or "").lower()
    found: list[str] = []
    for d in FOCUS_DIMENSIONS:
        if any(kw.lower() in q_low for kw in d.keywords):
            found.append(d.key)
    return found or [d.key for d in FOCUS_DIMENSIONS]


@dataclass(frozen=True)
class SearchTerms:
    ai: str
    ai_safety: str
    ai_defense: str
    ai_employment: str
    ai_infrastructure: str


LOCAL_TERMS = {
    "zh": SearchTerms("人工智能 OR AI", "安全 OR 治理 OR 监管", "国防 OR 军事 OR 军队",
                      "就业 OR 岗位 OR 民生 OR 教育", "算力 OR 数据中心 OR 芯片"),
    "en": SearchTerms('AI OR "artificial intelligence"', "safety OR regulation OR governance",
                      "defence OR defense OR military OR army", "jobs OR employment OR workforce OR education OR workers",
                      'infrastructure OR "data centers" OR "data centres" OR chips'),
    "ru": SearchTerms('ИИ OR "искусственный интеллект"', "безопасность OR регулирование",
                      "оборона OR армия OR военные OR армии OR Минобороны", "работа OR занятость OR образование",
                      "инфраструктура OR ЦОД OR чипы"),
    "ja": SearchTerms("AI OR 人工知能", "安全 OR 規制 OR ガバナンス", "防衛 OR 軍事 OR 自衛隊",
                      "雇用 OR 仕事 OR 教育", "データセンター OR 半導体 OR インフラ"),
    "fr": SearchTerms('IA OR "intelligence artificielle"', "sécurité OR régulation OR réglementation",
                      "défense OR militaire OR armée", "emploi OR travail OR éducation",
                      'infrastructures OR "centres de données" OR puces'),
    "de": SearchTerms('KI OR "künstliche Intelligenz"', "Sicherheit OR Regulierung",
                      "Bundesheer OR Verteidigung OR Militär", "Arbeitsmarkt OR Jobs OR Bildung",
                      "Rechenzentrum OR Rechenzentren OR Infrastruktur OR Chips"),
    "sw": SearchTerms('"akili bandia" OR "akili mnemba" OR AI', "usalama OR udhibiti",
                      "ulinzi OR jeshi", "ajira OR kazi OR elimu", 'miundombinu OR "kituo cha data"'),
    "hi": SearchTerms('एआई OR AI OR "कृत्रिम बुद्धिमत्ता"', "सुरक्षा OR नियमन",
                      "रक्षा OR सेना OR सैन्य", "नौकरी OR रोजगार OR शिक्षा", '"डेटा सेंटर" OR चिप OR बुनियादी'),
    "tr": SearchTerms('"yapay zeka" OR "yapay zekâ"', "güvenlik OR düzenleme",
                      "savunma OR askeri OR ordu", "istihdam OR iş OR eğitim", 'altyapı OR "veri merkezi" OR çip'),
    "id": SearchTerms('AI OR "kecerdasan buatan"', 'keamanan OR regulasi OR "tata kelola"',
                      "pertahanan OR militer OR TNI", 'pekerjaan OR "tenaga kerja" OR pendidikan',
                      'infrastruktur OR "pusat data" OR chip'),
    "ar": SearchTerms('"الذكاء الاصطناعي"', "أمن OR سلامة OR تنظيم", "الدفاع OR الجيش OR العسكرية",
                      "الوظائف OR العمل OR التعليم", '"مراكز البيانات" OR الرقائق OR "البنية التحتية"'),
}


def build_search_queries(country: CountryProfile, dim: FocusDimension,
                         custom_query: str = "") -> list[tuple[str, str]]:
    """自定义关键词只能补充本地查询，不能改变国家、语种或后续的来源校验。"""
    def in_title(terms: str) -> str:
        return "(" + " OR ".join("intitle:" + word for word in terms.split(" OR ")) + ")"

    sites = " OR ".join(f"site:{domain}" for domain in country.media_domains)
    queries = []
    for lang in country.languages:
        terms = LOCAL_TERMS[lang]
        query = f"{country.local_name} {in_title(terms.ai)} {in_title(getattr(terms, dim.key))} ({sites})"
        if custom_query.strip():
            query += f" {custom_query.strip()}"
        queries.append((query, lang))
    return queries
