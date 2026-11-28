import json
from pathlib import Path
import httpx
import pytest
from PIL import Image
from playcompass.provider import Gateway
from playcompass.schema import PlayPlan
from playcompass.util import config

def test_image_request_model_fallback_and_secret_free_ledger(tmp_path,monkeypatch):
    cfg=config();cfg["api"]["min_interval_s"]=0
    for value in cfg["roles"].values(): monkeypatch.delenv(value,raising=False)
    monkeypatch.setenv("PLAYCOMPASS_BASE_URL","https://api.openai.com/v1")
    monkeypatch.setenv("PLAYCOMPASS_API_KEY","TEST_SECRET_NOT_REAL")
    monkeypatch.setenv("PLAYCOMPASS_MODEL","configured-model")
    monkeypatch.setattr("playcompass.provider.ROOT",tmp_path)
    image=tmp_path/"runs/frame.png";image.parent.mkdir();Image.new("RGB",(16,16),"blue").save(image)
    seen={}
    def post(url,**kwargs):
        seen.update(url=url,**kwargs)
        answer={"probes":[{"id":"p","purpose":"test","actions":[{"key":"wait","frames":1}]}]}
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(answer)}}],"usage":{"total_tokens":10}})
    monkeypatch.setattr(httpx,"post",post)
    ledger=tmp_path/"usage.jsonl";gateway=Gateway(cfg,ledger)
    assert gateway.missing()==[]
    answer=gateway.request("playtester","Return JSON",{},PlayPlan,[image])
    assert answer.probes[0].id=="p"
    assert seen["url"]=="https://api.openai.com/v1/chat/completions"
    assert seen["json"]["model"]=="configured-model"
    assert seen["json"]["messages"][1]["content"][1]["type"]=="image_url"
    assert "TEST_SECRET" not in ledger.read_text()
    assert "base64" not in ledger.read_text()

def test_api_budget_counts_retry_attempts(tmp_path,monkeypatch):
    cfg=config();cfg["api"]["min_interval_s"]=0;cfg["api"]["max_calls"]=1;cfg["api"]["retries"]=1
    monkeypatch.setenv("PLAYCOMPASS_BASE_URL","https://api.openai.com/v1")
    monkeypatch.setenv("PLAYCOMPASS_API_KEY","TEST_KEY")
    monkeypatch.setenv("PLAYCOMPASS_MODEL","test-model")
    monkeypatch.setattr(httpx,"post",lambda *a,**k:httpx.Response(429))
    monkeypatch.setattr("time.sleep",lambda _:None)
    g=Gateway(cfg,tmp_path/"usage.jsonl")
    with pytest.raises(RuntimeError,match="budget"):g.request("reviewer","JSON",{},PlayPlan)
    assert g.calls==1

def test_invalid_or_external_images_rejected_before_api(tmp_path,monkeypatch):
    cfg=config();cfg["api"]["min_interval_s"]=0
    monkeypatch.setattr("playcompass.provider.ROOT",tmp_path)
    monkeypatch.setenv("PLAYCOMPASS_BASE_URL","https://api.openai.com/v1")
    monkeypatch.setenv("PLAYCOMPASS_API_KEY","TEST_KEY")
    monkeypatch.setenv("PLAYCOMPASS_MODEL","test-model")
    (tmp_path/"runs").mkdir()
    outside=tmp_path/"secret.png";outside.write_text("not an image")
    invalid=tmp_path/"runs/invalid.png";invalid.write_text("not an image")
    link=tmp_path/"runs/link.png";link.symlink_to(outside)
    gateway=Gateway(cfg,tmp_path/"usage.jsonl")
    for path in (outside,invalid,link):
        with pytest.raises(ValueError):gateway.request("reviewer","JSON",{},PlayPlan,[path])
    assert gateway.calls==0

def test_gateway_respects_configured_serial_request_spacing(tmp_path,monkeypatch):
    cfg=config();cfg["api"]["min_interval_s"]=10.1
    for key,value in {"PLAYCOMPASS_BASE_URL":"https://api.openai.com/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    clock={"now":105.0};sleeps=[]
    monkeypatch.setattr(Gateway,"_last_request",100.0)
    monkeypatch.setattr("time.monotonic",lambda:clock["now"])
    def sleep(seconds):
        sleeps.append(seconds);clock["now"]+=seconds
    monkeypatch.setattr("time.sleep",sleep)
    answer={"probes":[{"id":"p","purpose":"test","actions":[{"key":"wait","frames":1}]}]}
    monkeypatch.setattr(httpx,"post",lambda *a,**k:httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(answer)}}]}))
    Gateway(cfg,tmp_path/"usage.jsonl").request("reviewer","JSON",{},PlayPlan)
    assert sleeps==pytest.approx([5.1])

def test_invalid_probe_total_is_retried_with_feedback_and_counted(tmp_path,monkeypatch):
    cfg=config();cfg["api"].update(min_interval_s=0,retries=1)
    for key,value in {"PLAYCOMPASS_BASE_URL":"http://127.0.0.1:8080/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    seen=[]
    def post(*args,**kwargs):
        seen.append(json.loads(json.dumps(kwargs["json"])))
        actions=[{"key":"wait","frames":240},{"key":"wait","frames":240}] if len(seen)==1 else [{"key":"wait","frames":30}]
        data={"probes":[{"id":"p","purpose":"test","actions":actions}]}
        return httpx.Response(200,json={"model":"served-model","choices":[{"message":{"content":json.dumps(data)}}]})
    monkeypatch.setattr(httpx,"post",post)
    gateway=Gateway(cfg,tmp_path/"usage.jsonl")
    result=gateway.request("playtester","Return JSON",{},PlayPlan)
    assert gateway.calls==2 and result.probes[0].actions[0].frames==30
    assert "450" in seen[1]["messages"][-1]["content"]
    assert "TEST_KEY" not in (tmp_path/"usage.jsonl").read_text()

def test_concurrent_requests_respect_slots_and_shared_call_budget(tmp_path,monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    cfg=config();cfg["api"].update(min_interval_s=0,retries=0,max_calls=3,max_concurrency=2)
    for key,value in {"PLAYCOMPASS_BASE_URL":"http://127.0.0.1:8080/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    guard=threading.Lock();state={"active":0,"peak":0,"posts":0};overlap=threading.Event()
    def post(*args,**kwargs):
        with guard:
            state["active"]+=1;state["posts"]+=1;state["peak"]=max(state["peak"],state["active"])
            if state["active"]>=2:overlap.set()
        overlap.wait(timeout=2)  # hold the first request until a second one runs, so the peak never depends on timing
        time.sleep(0.02)
        with guard:state["active"]-=1
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps({"probes":[{"id":"p","purpose":"test","actions":[{"frames":1}]}]})}}]})
    monkeypatch.setattr(httpx,"post",post)
    gateway=Gateway(cfg,tmp_path/"usage.jsonl")
    def job(_):
        try:gateway.request("reviewer","JSON",{},PlayPlan);return "ok"
        except RuntimeError as exc:
            assert "budget" in str(exc);return "budget"
    with ThreadPoolExecutor(max_workers=8) as executor:results=list(executor.map(job,range(8)))
    assert state["peak"]==2 and state["posts"]==gateway.calls==3
    assert results.count("ok")==3 and results.count("budget")==5

def test_disallowed_developer_edit_is_corrected_before_filesystem_mutation(tmp_path,monkeypatch):
    from playcompass.runtime import validate_edits
    from playcompass.schema import Development
    cfg=config();cfg["api"].update(min_interval_s=0,retries=1)
    for key,value in {"PLAYCOMPASS_BASE_URL":"http://127.0.0.1:8080/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    project=tmp_path/"game";project.mkdir();(project/"main.gd").write_text("original")
    attempts=[]
    def post(*args,**kwargs):
        attempts.append(kwargs["json"]["messages"])
        edits=[{"path":"README.md","content":"claim"}] if len(attempts)==1 else []
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps({"rationale":"No justified change","edits":edits})}}]})
    monkeypatch.setattr(httpx,"post",post)
    g=Gateway(cfg,tmp_path/"usage.jsonl")
    answer=g.request("developer","JSON",{},Development,validator=lambda value:validate_edits(project,value.edits))
    assert g.calls==2 and answer.edits==[]
    assert "README.md" in attempts[1][-1]["content"]
    assert not (project/"README.md").exists() and (project/"main.gd").read_text()=="original"

def test_labeled_images_keep_side_order_and_role_reasoning(tmp_path,monkeypatch):
    import base64,io
    cfg=config();cfg["api"].update(min_interval_s=0,extra_body={"reasoning_effort":"medium"},role_extra_body={"meta":{"reasoning_effort":"high"}})
    monkeypatch.setattr("playcompass.provider.ROOT",tmp_path)
    for key,value in {"PLAYCOMPASS_BASE_URL":"http://127.0.0.1:8080/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    folder=tmp_path/"runs";folder.mkdir();paths=[]
    for side,color in (("a","red"),("b","blue")):
        p=folder/(side+".png");Image.new("RGB",(8,8),color).save(p);paths.append(p)
    def post(*args,**kwargs):
        body=kwargs["json"];parts=body["messages"][1]["content"]
        assert body["reasoning_effort"]=="high"
        assert parts[1]["text"]=="Evidence image: A/frame-000"
        assert parts[3]["text"]=="Evidence image: B/frame-000"
        colors=[]
        for index in (2,4):
            raw=base64.b64decode(parts[index]["image_url"]["url"].split(",",1)[1])
            with Image.open(io.BytesIO(raw)) as picture:colors.append(picture.getpixel((0,0)))
        assert colors==[(255,0,0),(0,0,255)]
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps({"probes":[{"id":"p","purpose":"test","actions":[{"frames":1}]}]})}}]})
    monkeypatch.setattr(httpx,"post",post)
    Gateway(cfg,tmp_path/"usage.jsonl").request("meta","JSON",{},PlayPlan,paths,image_labels=["A/frame-000","B/frame-000"])

def test_invented_review_citation_is_retried_before_acceptance(tmp_path,monkeypatch):
    from playcompass.agents import validate_review
    from playcompass.schema import Review,Rubric,Criterion
    cfg=config();cfg["api"].update(min_interval_s=0,retries=1)
    for key,value in {"PLAYCOMPASS_BASE_URL":"http://127.0.0.1:8080/v1","PLAYCOMPASS_API_KEY":"TEST_KEY","PLAYCOMPASS_MODEL":"test"}.items():
        monkeypatch.setenv(key,value)
    rubric=Rubric(criteria=[Criterion(id="motion",description="Moves",requirement="Move",evidence_required="Frames",weight=1)])
    evidence={"frames":[{"id":"actual:f00015"}],"probes":[]};attempts=[]
    def post(*args,**kwargs):
        attempts.append(kwargs["json"]["messages"])
        citation="invented:f00015" if len(attempts)==1 else "actual:f00015"
        result={"findings":[{"criterion_id":"motion","status":"pass","evidence_ids":[citation],"explanation":"Observed"}],"repair_plan":"None"}
        return httpx.Response(200,json={"choices":[{"message":{"content":json.dumps(result)}}]})
    monkeypatch.setattr(httpx,"post",post)
    g=Gateway(cfg,tmp_path/"usage.jsonl")
    result=g.request("reviewer","JSON",{"evidence":evidence},Review,validator=lambda value:validate_review(value,rubric,evidence))
    assert g.calls==2 and result.findings[0].evidence_ids==["actual:f00015"]
    assert "invented:f00015" in attempts[1][-1]["content"]
