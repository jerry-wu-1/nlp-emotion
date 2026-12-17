(timing, meta, page, rendered) => {
    const revision = document.getElementById("audio-tab").dataset.revision || "0";
    if (!page?.valid || String(page.revision) !== revision) return [];
    // 紀錄只存在這個頁面的 DOM，不保存音檔、輸入元件或伺服器狀態。
    const log = document.querySelector("#analysis-history .history-log");
    // 自動紀錄與手動紀錄都使用同一幀的已轉義卡片，避免依賴 Gradio 更新 DOM 的順序。
    const snapshot = document.createElement("template");
    snapshot.innerHTML = rendered + page.panels;
    const decision = snapshot.content.querySelector(".decision:not(.idle)");
    const panels = snapshot.content.querySelectorAll(".fusion-compare, .analysis-grid");
    if (!log || !decision || !panels.length || !timing) return [];

    const list = log.querySelector(".history-list");
    const count = log.querySelector(".history-count");
    const clear = log.querySelector(".history-clear");
    const element = (tag, css, text) => {
        const node = document.createElement(tag);
        node.className = css;
        if (text != null) node.textContent = text;
        return node;
    };

    // 從各筆快照讀取當時顯示的數值；不受目前模式、滑桿或其他分析影響。
    function readEntry(entry) {
        const view = entry.querySelector(".history-snapshot") || entry.querySelector("template").content;
        const result = view.querySelector(".decision");
        const [speech, voice, text] = view.querySelector(".analysis-results").children;
        const get = (node, selector) => node.querySelector(selector)?.textContent.trim() || "—";
        const scores = Object.fromEntries(Array.from(text.querySelectorAll(".bar"),
            bar => [get(bar, "span"), get(bar, "b")]));
        const weight = result.dataset.weight;
        const voiceLabel = get(voice, ".prediction");
        const top = get(voice, ".bar b");
        return {
            "目前規則判讀": get(result, ".verdict"),
            "原版規則": get(view, '[data-model="rule"] .relation'),
            "F 基礎 MLP": get(view, '[data-model="F"] .relation'),
            "I 雙分支 MLP": get(view, '[data-model="I"] .relation'),
            "L19 線性分類": get(view, '[data-model="L19"] .relation'),
            "融合規則": get(result, ".rule"),
            "逐字稿": get(result, ".quote"),
            "融合模式": result.dataset.strategy || "原始模式",
            "語音權重": weight ? "SenseVoice " + weight + "% · emotion2vec+ " + (100 - Number(weight)) + "%" : "—",
            "SenseVoiceSmall": get(speech, ".prediction"),
            "emotion2vec+": voiceLabel === "—" ? get(voice, ".muted")
                : top !== "—" && !voiceLabel.includes("%") ? voiceLabel + " · " + top : voiceLabel,
            "雙語音加權分數": result.dataset.weighted || get(result, ".mix-scores"),
            "語音方向": result.dataset.speech,
            "文字分類": result.dataset.text,
            "文字正面": scores["正面"] || "—",
            "文字中立": scores["中立"] || "—",
            "文字負面": scores["負面"] || "—"
        };
    }

    function compare(entries) {
        const table = element("table", "history-comparison");
        table.setAttribute("aria-label", "兩筆分析結果比較");
        const head = table.createTHead().insertRow();
        const times = entries.map(entry => entry.querySelector(".history-time").textContent);
        for (const title of ["分析項目", "A · " + times[0], "B · " + times[1]]) {
            const header = element("th", "", title);
            header.scope = "col";
            head.append(header);
        }
        const body = table.createTBody();
        const [a, b] = entries.map(readEntry);
        for (const label of Object.keys(a)) {
            if (a[label] === "—" && b[label] === "—") continue;
            const row = body.insertRow();
            if (a[label] !== b[label]) row.className = "comparison-different";
            const header = element("th", "", label);
            header.scope = "row";
            row.append(header, element("td", "", a[label]), element("td", "", b[label]));
        }
        return table;
    }

    function updateSelection(show = false) {
        const selected = Array.from(list.querySelectorAll(".history-item:has(.history-select:checked)"));
        const full = selected.length === 2;
        for (const box of list.querySelectorAll(".history-select")) box.disabled = full && !box.checked;
        log.querySelector(".comparison-status").textContent = full ? "已選 2 筆，底色標出差異"
            : selected.length ? "再勾選 1 筆即可比較" : "勾選 2 筆並排比較";
        log.querySelector(".comparison-reset").hidden = !selected.length;
        log.querySelector(".history-comparison")?.remove();
        if (full) {
            list.before(compare(selected));
            if (show) log.querySelector(".history-tools").scrollIntoView({block: "start"});
        }
    }

    if (!clear.onclick) {
        const tools = element("div", "comparison-tools");
        const status = element("span", "comparison-status");
        status.setAttribute("role", "status");
        const reset = element("button", "comparison-reset", "取消選取");
        reset.type = "button";
        reset.onclick = () => {
            for (const box of list.querySelectorAll(".history-select:checked")) box.checked = false;
            updateSelection();
        };
        tools.append(status, reset);
        clear.before(tools);
        clear.onclick = () => {
            list.replaceChildren();
            updateSelection();
            count.textContent = "0";
            log.open = false;
        };
        // 從上一頁快取返回時也不要還原紀錄。
        window.addEventListener("pagehide", clear.onclick);
    }

    const item = element("details", "history-item");
    const summary = element("summary", "history-summary");
    const now = new Date().toLocaleTimeString("zh-TW", {hour12: false});
    const transcript = decision.querySelector(".quote")?.textContent || "無逐字稿";
    const verdict = decision.querySelector(".verdict").textContent;
    const setting = decision.dataset.weight ? "SV " + decision.dataset.weight + "%" : decision.dataset.strategy;
    const box = element("input", "history-select");
    box.type = "checkbox";
    box.autocomplete = "off";
    box.setAttribute("aria-label", "比較 " + now + " " + transcript.slice(0, 30));
    box.onclick = event => event.stopPropagation();
    box.onchange = () => updateSelection(true);
    summary.append(
        box,
        element("time", "history-time", now),
        element("span", "history-quote", setting + " · " + transcript),
        element("span", "history-direction", "語音 " + decision.dataset.speech),
        element("span", "history-direction", "文字 " + decision.dataset.text),
        element("strong", "history-verdict", verdict)
    );

    // 原始資料另以 textContent 呈現。
    const view = element("div", "history-snapshot");
    view.append(decision, ...panels);
    decision.removeAttribute("aria-live");
    const raw = element("details", "history-meta");
    raw.append(element("summary", "", "原始標籤與執行細節"),
               element("pre", "", JSON.stringify(meta, null, 2)));
    view.append(element("div", "history-timing", timing), raw);
    // 收合時保留在該列的 template，仍可比較，且不與當前儀表板混淆。
    function attachSnapshot(entry, content) {
        const stored = document.createElement("template");
        stored.content.append(content);
        entry.append(stored);
        entry.ontoggle = () => (entry.open ? entry : stored.content).append(content);
    }
    item.append(summary);
    attachSnapshot(item, view);
    list.prepend(item);
    if (list.childElementCount > 20) {
        const oldest = list.lastElementChild;
        if (oldest.querySelector(".history-select:checked")) log.querySelector(".comparison-reset").click();
        oldest.remove();
    }
    count.textContent = String(list.childElementCount);
    updateSelection();
    const save = document.querySelector("#save-view");
    if (save) {
        save.dataset.saved = "1";
        setTimeout(() => delete save.dataset.saved, 1100);
    }
    return [];
}
