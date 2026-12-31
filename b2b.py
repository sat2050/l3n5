import os
import textwrap

TARGET = os.path.join("services", "studio_ui_service.py")

PART2B = textwrap.dedent("""\
    def serve(self) -> None:
        service = self
        html_page = self._build_html().encode("utf-8")

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(html_page)
                elif u.path == "/api/clips":
                    data = json.dumps(service.catalog.search()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(data)
                elif u.path == "/media":
                    qs = parse_qs(u.query)
                    cid = qs.get("id", [""])[0]
                    kind = qs.get("kind", ["file"])[0]
                    col = "thumbnail_path" if kind == "thumb" else "file_path"
                    with sqlite3.connect(service.db_path) as conn:
                        row = conn.execute(f"SELECT {col} FROM clips WHERE clip_id=?", (cid,)).fetchone()
                    fp = row[0] if row else ""
                    if not fp or not os.path.exists(fp):
                        self.send_error(404)
                        return
                    fsize = os.path.getsize(fp)
                    ctype = mimetypes.guess_type(fp)[0] or "application/octet-stream"
                    rng = self.headers.get("Range")
                    if rng:
                        m = re.match(r"bytes=(\d+)-(\d*)", rng)
                        s = int(m.group(1))
                        e = int(m.group(2)) if m.group(2) else fsize - 1
                        self.send_response(206)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {s}-{e}/{fsize}")
                        self.send_header("Content-Length", str(e - s + 1))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            f.seek(s)
                            self.wfile.write(f.read(e - s + 1))
                    else:
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Length", str(fsize))
                        self.end_headers()
                        with open(fp, "rb") as f:
                            self.wfile.write(f.read())

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
                if self.path == "/api/update":
                    ok = service.update_metadata(body["clip_id"], body["label"], body["site"], body["people"], body["tags"])
                    res = {"ok": ok}
                elif self.path == "/api/trim":
                    res = service.trim_existing_clip(body["clip_id"], body["start"], body["end"])
                elif self.path == "/api/delete":
                    res = {"ok": service.delete_clip(body["clip_id"])}
                else:
                    res = {"ok": False}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(res).encode("utf-8"))

        url = f"http://127.0.0.1:{self.port}"
        print(f"L3N5_z0s0 Interactive Studio running at {url} (Press Ctrl+C to stop)")
        webbrowser.open(url)
        ThreadingHTTPServer(("127.0.0.1", self.port), Handler).serve_forever()
""")

with open(TARGET, "a", encoding="utf-8", newline="\n") as f:
    f.write("\n" + textwrap.indent(PART2B, "    "))
print("[3/4] Appended serve() to services/studio_ui_service.py.")
