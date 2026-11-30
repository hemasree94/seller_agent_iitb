"use strict";
// Chat with the seller agent (demo/app.py). All text is rendered with textContent, never innerHTML,
// because messages may contain markup or injection attempts.

const $ = (id) => document.getElementById(id);
const rupees = (n) => "₹" + Math.round(n).toLocaleString("en-IN");
let CHAT = null, BUSY = false;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}

async function api(path, body) {
  const res = await fetch(path, {method: "POST", headers: {"Content-Type": "application/json"},
                                 body: JSON.stringify(body || {})});
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || res.statusText);
  return data;
}

function scrollDown() { $("messages").scrollTop = $("messages").scrollHeight; }

function bubble(who, text, extra) {
  const b = el("div", `msg ${who}`);
  b.appendChild(el("div", "msg-text", text));
  if (extra) b.appendChild(el("div", "msg-order", extra));
  $("messages").appendChild(b);
  scrollDown();
}

function note(text, cls) {
  $("messages").appendChild(el("div", `note ${cls || ""}`, text));
  scrollDown();
}

function showReplies(replies) {
  for (const r of replies) bubble("agent", r.text || "(no message)", r.order ? `${r.order} · ${rupees(r.total)}` : null);
}

function setBusy(on) {
  BUSY = on;
  $("typing").classList.toggle("hidden", !on);
  $("text").disabled = on;
  $("composer").querySelector("button").disabled = on;
}

async function newChat() {
  $("messages").replaceChildren();
  $("composer").classList.remove("hidden");
  setBusy(true);
  try {
    const data = await api("/api/chat");
    CHAT = data.id;
    showReplies(data.replies);
  } catch (e) { note("Could not reach the agent: " + e.message, "bad"); }
  setBusy(false);
  $("text").focus();
}

async function send(text) {
  if (!CHAT || BUSY || !text) return;
  bubble("user", text);
  $("text").value = "";
  setBusy(true);
  try {
    const data = await api(`/api/chat/${CHAT}`, {text});
    showReplies(data.replies);
    if (data.outcome) {
      note(data.outcome.text, data.outcome.ended === "deal" ? "good" : "");
      $("composer").classList.add("hidden");
    }
  } catch (e) { note(e.message, "bad"); }
  setBusy(false);
  $("text").focus();
}

$("composer").addEventListener("submit", (e) => { e.preventDefault(); send($("text").value.trim()); });
$("new-chat").onclick = newChat;
newChat();
