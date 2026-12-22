"""阶段 2：天津市房屋专项维修资金政策抓取与本地种子加载（12 份全周期政策语料）。"""

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import RAW_DIR

ZJW_SEARCH_API = "https://zfcxjs.tj.gov.cn/igs/front/search.jhtml"
ZJW_SEARCH_CODE = "fab9fb7b575b42b99893754a027a6e49"
ZJW_SITE_ID = 82
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; TJRepairFundStudyBot/1.0)"}


def _extract_clean_body(html: str) -> str:
    """优先提取政务网正文容器，过滤导航栏与页脚噪音。"""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "iframe"]):
        tag.decompose()
    for sel in (
        ".trs_editor_view",
        ".TRS_Editor",
        ".xl-content",
        ".article-content",
        ".view",
        "#zoom",
        "article",
    ):
        el = soup.select_one(sel)
        if el:
            txt = "\n".join(ln.strip() for ln in el.get_text("\n").splitlines() if ln.strip())
            if len(txt) >= 60:
                return txt
    return "\n".join(ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip())


def _infer_status(title: str, content: str) -> str:
    """根据标题和正文开头自动标注政策时效状态。"""
    head = f"{title} {content[:120]}"
    if any(k in title for k in ("征求意见", "草案", "意见稿")):
        return "DRAFT"
    if any(k in head for k in ("已废止", "予以废止", "宣布失效", "不再执行")):
        return "EXPIRED"
    return "ACTIVE"


def crawl_tj_zjw_policies(
    target_chars: int = 85000,
    max_docs: int = 80,
    sleep_sec: float = 0.25,
) -> dict:
    """
    从天津市住房和城乡建设委员会官网公开检索接口批量抓取房屋专项维修资金相关政策与政策问答，
    默认抓取至约 8.5 万字，自动去重、清洗正文并落盘到 data/raw/。
    """
    keywords = [
        "商品房屋专项维修资金",
        "应急解危专项资金",
        "房屋专项维修资金",
        "维修资金",
    ]
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    candidates: list[dict] = []

    for kw in keywords:
        for page_no in range(1, 7):
            params = {
                "code": ZJW_SEARCH_CODE,
                "siteId": ZJW_SITE_ID,
                "searchWord": kw,
                "pageNumber": page_no,
                "pageSize": 20,
            }
            try:
                r = requests.get(ZJW_SEARCH_API, params=params, headers=HEADERS, timeout=15)
                r.raise_for_status()
                items = (r.json().get("page") or {}).get("content") or []
            except Exception as e:
                print(f"[warn] 检索失败 kw={kw} page={page_no}: {e}")
                break
            if not items:
                break
            for it in items:
                url = (it.get("url") or it.get("docpuburl") or "").strip()
                raw_title = it.get("title") or it.get("doctitle") or ""
                title = re.sub(r"<[^>]+>", "", raw_title).strip()
                if not url or not url.startswith("http") or not url.lower().endswith((".html", ".htm", ".shtml")):
                    continue
                if url in seen_urls or title in seen_titles:
                    continue
                if not any(k in title for k in ("维修资金", "维修基金", "应急解危", "物业", "住宅", "电梯")):
                    continue
                seen_urls.add(url)
                seen_titles.add(title)
                candidates.append(
                    {
                        "title": title,
                        "url": url,
                        "pub_time": (it.get("docpubtime") or it.get("trs_time") or "")[:10],
                    }
                )
            time.sleep(0.15)

    # 优先抓取政策文件、办法、通知、细则、政策问答
    def _priority(item: dict) -> tuple[int, str]:
        u, t = item["url"], item["title"]
        if any(k in u for k in ("/zcwj/", "/xxgk_", "/zcjd/", "/zcwd/")):
            p = 0
        elif any(k in t for k in ("办法", "通知", "规定", "细则", "意见", "问答")):
            p = 1
        else:
            p = 2
        return (p, item["pub_time"])

    candidates.sort(key=_priority)
    print(f"检索到去重候选页面 {len(candidates)} 条，开始抓取正文（目标约 {target_chars} 字）...")

    total_chars = 0
    saved = 0
    for idx, item in enumerate(candidates, 1):
        if saved >= max_docs or total_chars >= target_chars:
            break
        url = item["url"]
        title = item["title"]
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            body = _extract_clean_body(resp.text)
        except Exception as e:
            print(f"  [skip] 抓取失败 {title[:25]}: {type(e).__name__}")
            continue

        if len(body) < 120:
            continue

        doc_hash = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
        doc_id = f"tj_zjw_{doc_hash}"
        status = _infer_status(title, body)
        record = {
            "doc_id": doc_id,
            "title": title,
            "status": status,
            "pub_time": item["pub_time"],
            "source_url": url,
            "content": body,
        }
        out_path = RAW_DIR / f"{doc_id}.json"
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        saved += 1
        total_chars += len(body)
        print(f"  [{saved:02d}] +{len(body):>5} 字 (累计 {total_chars:>6} 字) [{status}] {title[:42]}")
        time.sleep(sleep_sec)

    print(f"\n抓取完成：共保存 {saved} 份官方政策/问答文件，累计 {total_chars} 字 -> {RAW_DIR}")
    return {"saved": saved, "total_chars": total_chars}


def fetch_webpage_to_raw(doc_id: str, title: str, url: str, status: str = "ACTIVE") -> Path:
    """抓取指定政策网页正文并保存为本地 JSON。"""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; TJRepairFundStudyBot/1.0)"}
    resp = requests.get(url, headers=headers, timeout=20)
    resp.raise_for_status()
    resp.encoding = resp.apparent_encoding or "utf-8"
    soup = BeautifulSoup(resp.text, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer"]):
        tag.decompose()

    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    record = {
        "doc_id": doc_id,
        "title": title,
        "status": status,
        "source_url": url,
        "content": text,
    }
    out_path = RAW_DIR / f"{doc_id}.json"
    out_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存：{out_path}（{len(text)} 字符）")
    return out_path


def create_demo_seed_docs(overwrite: bool = False) -> list[Path]:
    """生成 12 份覆盖全业务场景的天津市房屋专项维修资金政策文件（含 ACTIVE / DRAFT / EXPIRED 及低文本扫描件样例）。"""
    seeds = [
        {
            "doc_id": "tj_wxzj_use_001",
            "title": "天津市商品房屋专项维修资金使用办法（现行有效节选）",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 总则与管理职责\n"
                "第一条 为规范本市商品房屋专项维修资金的使用管理，保障房屋共用部位、共用设施设备的维修和正常使用，"
                "维护专项维修资金所有者的合法权益，结合本市实际，制定本办法。\n"
                "第二条 商品房屋专项维修资金使用遵循“专户存储、专款专用、业主决策、公开透明”的原则，专项用于房屋保修期满后"
                "共用部位、共用设施设备的维修和更新、改造，不得挪作他用。\n"
                "第三条 市住房城乡建设委负责全市专项维修资金使用的指导和监督管理；市住房保障服务中心负责全市专项维修资金使用的日常管理；"
                "区住房建设委负责本辖区内专项维修资金使用的指导、监督管理与备案审核；街道办事处（乡镇人民政府）负责本辖区内物业项目"
                "业主大会和业主委员会使用房屋专项维修资金工作的监督、指导和协调。\n"
                "第二章 常规使用与业主表决\n"
                "第八条 常规使用专项维修资金的，应当经专有部分面积占比三分之二以上的业主且人数占比三分之二以上的业主参与表决，"
                "并经参与表决专有部分面积过半数的业主且参与表决人数过半数的业主同意（即“双三分之二参与、双过半同意”）。\n"
                "第九条 使用方案应当在物业管理区域内显著位置公示，公示期不少于7日。公示内容包括维修和更新、改造项目、"
                "费用预算、列支范围、施工单位选择方式及分摊明细。业主对公示内容有异议的，可以在公示期内向业主委员会或物业服务企业提出。\n"
                "第三章 应急使用\n"
                "第十二条 发生下列危及房屋使用和人身财产安全的紧急情况，需要立即对共用部位、共用设施设备进行维修和更新、改造的，"
                "可以不经过业主表决，直接按规定申请应急使用程序或应急解危专项资金：\n"
                "（一）电梯故障危及人身安全，经特种设备检验检测机构或安全监督管理部门出具整改意见的；\n"
                "（二）屋面、外墙严重渗漏，影响业主正常居住使用的；\n"
                "（三）消防设施设备故障，消防救援机构出具责令改正通知书的；\n"
                "（四）楼体外立面存在脱落危险、二次供水设施故障或排水管道严重堵塞爆裂的。\n"
                "第十三条 应急使用维修资金的，申请人应当在应急维修方案确定后及时在小区显著位置进行公示，公示期一般不少于5日，"
                "维修竣工验收后还应当将工程决算与费用分摊清册再次公示，接受业主监督。"
            ),
        },
        {
            "doc_id": "tj_wxzj_emergency_002",
            "title": "天津市已交存维修资金房屋应急解危专项资金管理办法（节选）",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 资金性质与来源\n"
                "第一条 本市房屋应急解危专项资金是从全市房屋专项维修资金统一存储产生的增值资金中结转建立的专项保障资金，"
                "以物业项目为单位设立明细账户统筹使用，不需要业主再额外个人出资交存。\n"
                "第二条 应急解危专项资金专门用于已建立房屋专项维修资金的物业项目，在屋面防水、外檐脱落、电梯故障、"
                "排水管道爆裂、消防设施损坏等出现无法正常使用、危及人身安全的紧急情况时的抢修和排险。\n"
                "第二章 申请主体与现场查验\n"
                "第五条 应急解危专项资金的申请人一般为业主大会或者业主委员会（或其委托的物业服务企业）；"
                "未成立业主大会或未选举产生业主委员会的，可由所在地居（村）民委员会代为申请使用。\n"
                "第六条 区住房建设委接到应急解危资金使用申请及突发故障证明材料后，应当在2个工作日内指派不少于2名工作人员"
                "到项目现场进行查验。经现场核实确属应急解危专项资金使用范围的，予以开工确认并同意立即组织抢修。\n"
                "第三章 竣工验收与结算划款\n"
                "第九条 应急抢修工程竣工验收合格后，申请人与施工单位应当按规定办理工程结算，并向全体相关业主公示费用明细。"
                "经业主委员会或居委会确认、区住建委审核通过后，由市房屋维修资金管理机构通知专户银行从该物业项目的应急解危专项资金"
                "明细账户中直接划转拨付至施工单位账户。"
            ),
        },
        {
            "doc_id": "tj_wxzj_deposit_003",
            "title": "天津市商品房屋专项维修资金交存与账户管理规定（节选）",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 首期交存标准\n"
                "第三条 购房人应当在办理房屋入住手续前，将首期商品房屋专项维修资金存入专户管理银行；"
                "未按规定交存首期专项维修资金的，开发建设单位不得将房屋交付购买人。\n"
                "第四条 本市商品房屋首期专项维修资金按房屋建筑安装工程每平方米造价的一定比例交存：\n"
                "不配备电梯的商品房屋，购房人按每平方米建安造价的5%交存，开发建设单位按1%交存；\n"
                "配备电梯的商品房屋，购房人按每平方米建安造价的5\n%至8\n%标准区分建筑层数交存，开发建设单位按1.5%交存。\n"
                "第二章 分户账查询与计息\n"
                "第九条 专项维修资金自存入专户之日起按国家规定计息，利息定期滚存计入业主分户账，归全体相关业主所有。\n"
                "第十条 业主可通过天津市房屋专项维修资金管理信息网、津心办 App 或专户管理银行网点查询本人房屋分户账余额、"
                "年度结息及历史使用分摊明细。\n"
                "第三章 续交触发条件\n"
                "第十一条 业主分户账面专项维修资金余额不足首期交存额30%的，应当及时续交。续交方案由业主大会决定；"
                "未成立业主大会的，由区住房建设委指导社区居委会组织业主表决确定续交标准与方式。"
            ),
        },
        {
            "doc_id": "tj_wxzj_process_004",
            "title": "天津市房屋专项维修资金常规使用办理流程指南",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "一、适用前提与申请主体\n"
                "物业服务企业、业主委员会或者相关业主均可作为常规使用申请人。维修项目必须属于保修期满后的共用部位或共用设施设备。\n"
                "二、标准办理步骤\n"
                "（一）现场查勘与编制方案：申请人对损坏部位拍照留存，编制维修和更新、改造方案、工程量清单、点位图及工程预算。\n"
                "（二）业主表决与方案公示：按“双三分之二参与、双过半同意”组织业主书面或电子表决，并在小区显著位置公示不少于7日。\n"
                "（三）区住建委备案审核：提交使用申请表、维修方案、表决结果、公示照片及施工合同等材料至房屋所在区住房建设委办理备案。\n"
                "（四）施工验收与审价拨付：工程预算达到规定金额的需委托第三方审价机构审价；竣工验收合格并公示工程决算及分摊清册无异议后，"
                "由维修资金管理机构通知专户银行划转维修资金至施工单位账户。"
            ),
        },
        {
            "doc_id": "tj_wxzj_scope_005",
            "title": "天津市物业区域共用部位与设施设备维修资金使用范围界定指南",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 允许列支的共用部位与设施设备\n"
                "第一条 共用部位包括：房屋的基础、承重墙体、柱、梁、楼板、屋顶以及户外的墙面、门厅、楼梯间、走廊通道等。\n"
                "第二条 共用设施设备包括：电梯、天线、照明、消防设施、绿地、道路、路灯、沟渠、池、井、非经营性车场车库、"
                "公益性文体设施和共用设施设备使用的房屋等。\n"
                "第二章 禁止从专项维修资金列支的情形\n"
                "第五条 下列费用不得从房屋专项维修资金中列支：\n"
                "（一）依法应当由建设单位或者施工单位承担的房屋保修期内的维修和更新、改造费用；\n"
                "（二）依法应当由供水、供电、供气、供热、通信、有线电视等专业经营单位承担的管线和设施设备维修、养护费用；\n"
                "（三）应当由当事人承担的因人为损坏房屋共用部位、共用设施设备所需的修复费用；\n"
                "（四）根据物业服务合同约定，应当由物业服务企业从物业服务费中支出的日常运行、保洁、小修养护费用。"
            ),
        },
        {
            "doc_id": "tj_wxzj_transfer_006",
            "title": "天津市房屋专项维修资金过户、退还与房屋灭失处理规定",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 房屋所有权转让（二手房过户）\n"
                "第一条 房屋所有权转让时，该房屋分户账中结余的专项维修资金随房屋所有权同时过户给受让人，"
                "原业主不得申请提取或退还。买卖双方应当在办理不动产转移登记后，及时办理维修资金分户账更名手续。\n"
                "第二章 房屋灭失与余额退还\n"
                "第四条 房屋因拆迁、倒塌等原因灭失的，业主可持不动产注销证明、身份证明及银行账户信息，"
                "向区住房建设委申请退还其分户账中结余的个人交存部分专项维修资金及利息；开发建设单位交存部分按规定统筹管理或返还。\n"
                "第三章 错缴与重复交存退还\n"
                "第六条 因信息录入错误或重复交存导致多缴专项维修资金的，交存人可在核实无误后凭交存凭证与身份证明申请原路退还。"
            ),
        },
        {
            "doc_id": "tj_wxzj_audit_007",
            "title": "天津市房屋专项维修资金工程审价、监理与决算公示规范",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 第三方工程审价与监理\n"
                "第一条 为防止虚报工程量与高估冒算，单次维修工程预算金额达到5万元以上（含5万元）的，"
                "应当委托具备相应资质的第三方工程造价咨询机构进行预算审核或竣工决算审价；审价费用可按规定计入维修工程成本。\n"
                "第二条 涉及电梯整体更新、大型外檐翻修、消防系统整体改造等专业性强或预算金额超过30万元的项目，"
                "应当委托第三方工程监理机构实施全过程施工监理。\n"
                "第二章 工程量清单与决算公示\n"
                "第五条 申请人提交维修方案时应当附规范的工程量清单、受损部位影像资料及维修点位图，确保每笔费用可核验、可追溯。\n"
                "第六条 维修工程竣工验收合格后，应当在小区显著位置公示竣工验收报告、审价报告结论及按户分摊清册，公示期不少于5日，"
                "公示无异议后方可办理资金最终拨付。"
            ),
        },
        {
            "doc_id": "tj_wxzj_elevator_ins_008",
            "title": "天津市使用房屋专项维修资金购买电梯商业维修保险指引",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 政策鼓励与适用对象\n"
                "第一条 本市鼓励已建立专项维修资金的住宅小区，探索“保险+服务”模式，使用专项维修资金或其增值收益"
                "为保修期满后的小区共用电梯购买商业维修保险，提高电梯故障响应速度并降低大额突发维修支出风险。\n"
                "第二章 表决与投保流程\n"
                "第三条 使用专项维修资金购买电梯商业维修保险的，投保方案（含保险公司、保障范围、保费标准、保险期限与分摊范围）"
                "应当依法经相关业主按“双三分之二参与、双过半同意”表决通过并公示不少于7日。\n"
                "第四条 保险期间内电梯发生约定范围内的零部件更换或大中修故障时，由保险公司按合同约定直接理赔维修，"
                "减少业主反复启动表决的等待时间。"
            ),
        },
        {
            "doc_id": "tj_wxzj_old_elevator_009",
            "title": "天津市老旧小区住宅电梯更新改造与维修资金衔接指引",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "第一章 老旧电梯更新重点支持范围\n"
                "第一条 重点支持使用年限超过15年（特别是20年以上）、故障率高、运行安全隐患突出且居民更新意愿强烈的住宅老旧电梯"
                "开展整体更新或重大改造。\n"
                "第二章 多渠道资金拼盘机制\n"
                "第三条 老旧住宅电梯更新改造费用，可统筹采用“财政定额补贴（含超长期特别国债支持）+ 房屋专项维修资金 + 业主自筹/公积金提取”"
                "的多渠道资金拼盘模式。\n"
                "第四条 对申请专项维修资金补足更新差额部分的，应当依法履行业主表决与公示程序；若电梯存在重大安全隐患被市场监管部门"
                "责令停用整改的，可按应急使用或应急解危程序先行排险，保障居民基本出行安全。"
            ),
        },
        {
            "doc_id": "tj_wxzj_draft_010",
            "title": "天津市商品房屋专项维修资金使用办法（修订征求意见稿示例）",
            "status": "DRAFT",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "说明：本文件为天津市住建委公开征求意见稿，目前尚未正式印发施行，不得作为现行执法或办理依据。\n"
                "拟修订内容一：明确五种紧急使用情形，包括屋面和外墙渗漏脱落、电梯故障及排水管道破裂、消防与监控及围墙大门损坏、"
                "其他影响住用安全需立即排险情形、以及经业主大会同意的其他紧急情形，可简化流程免于常规复杂表决。\n"
                "拟修订内容二：拟推广全市统一的电子表决平台，细化社区党组织对资金使用可行性和必要性的论证把关要求，"
                "并明确电梯、消防等专业部门人员依法依规参与论证。"
            ),
        },
        {
            "doc_id": "tj_wxzj_expired_011",
            "title": "天津市商品房屋专项维修资金使用暂行规定（已废止旧规示例）",
            "status": "EXPIRED",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": (
                "提示：本规定已随《民法典》施行及新办法出台而废止，仅作历史口径对照，不得作为现行办理依据。\n"
                "旧第八条（已废止）：此前规定常规使用维修资金须经专有部分占建筑物总面积三分之二以上的业主且占总人数三分之二以上的业主"
                "直接同意（即旧“双三分之二直接同意”口径；现行有效规定已调整为“双三分之二参与表决、双过半同意”）。"
            ),
        },
        {
            "doc_id": "tj_wxzj_scan_notice_012",
            "title": "关于某区维修资金专户银行变更的扫描件公告（低文本密度示例）",
            "status": "ACTIVE",
            "source_url": "https://zfcxjs.tj.gov.cn/",
            "content": "详见附件扫描件PDF，本页仅含盖章图片，正文需经OCR识别。",
        },
    ]
    written: list[Path] = []
    for item in seeds:
        path = RAW_DIR / f"{item['doc_id']}.json"
        if overwrite or not path.exists():
            path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"已写入种子文件：{path.name}")
        else:
            print(f"已存在跳过：{path.name}")
        written.append(path)
    return written


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="生成或抓取天津市房屋维修资金政策原始文件")
    ap.add_argument("--crawl", action="store_true", help="从天津市住建委官网批量抓取真实政策文件")
    ap.add_argument("--target-chars", type=int, default=85000, help="批量抓取目标总字数，默认 85000")
    ap.add_argument("--max-docs", type=int, default=80, help="最多抓取文档篇数，默认 80")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已有同名种子文件")
    args = ap.parse_args()
    if args.crawl:
        crawl_tj_zjw_policies(target_chars=args.target_chars, max_docs=args.max_docs)
    else:
        create_demo_seed_docs(overwrite=args.overwrite)
