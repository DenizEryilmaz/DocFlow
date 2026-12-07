import { useMemo, useState } from "react";
import { DocFlowApi } from "./api";
import { PackagePrepView } from "./PackagePrepView";

export function App() {
  const [token, setToken] = useState("dev-tenant-a-admin");
  const api = useMemo(() => new DocFlowApi(token), [token]);

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <strong>DocFlow</strong>
          <span className="subtitle">RAG-Öncesi Belge Hazırlama &amp; Sürümlü Paket Servisi</span>
        </div>
        <div className="auth-box">
          <label>
            Jeton
            <input value={token} onChange={(e) => setToken(e.target.value)} />
          </label>
        </div>
      </header>

      <PackagePrepView api={api} />
    </div>
  );
}
