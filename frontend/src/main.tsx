import { createRoot } from "react-dom/client";
import { BrowserRouter, Routes, Route, Link } from "react-router-dom";
import { AppShell } from "./AppShell";
import { WikiHome } from "./WikiHome";
import { WikiDirectory } from "./WikiDirectory";
import { PapersPage } from "./PapersPage";
import { EntryDetail } from "./EntryDetail";
import { AskPage } from "./AskPage";
import { InterviewPage } from "./InterviewPage";
import { PracticePage } from "./PracticePage";
import { SettingsPage } from "./SettingsPage";
import { GrowthPage } from "./GrowthPage";
import { RealInterviewsPage } from "./RealInterviewsPage";
import "./styles.css";
createRoot(document.getElementById("root")!).render(
  <BrowserRouter>
    <Routes>
      <Route element={<AppShell />}>
        <Route index element={<WikiHome />} />
        <Route path="wiki" element={<WikiDirectory />} />
        <Route path="entries/:id" element={<EntryDetail />} />
        <Route path="papers" element={<PapersPage />} />
        <Route path="ask" element={<AskPage />} />
        <Route path="interview" element={<InterviewPage />} />
        <Route path="practice" element={<PracticePage />} />
        <Route path="growth" element={<GrowthPage />} />
        <Route path="real-interviews" element={<RealInterviewsPage />} />
        <Route path="settings" element={<SettingsPage />} />
        <Route
          path="*"
          element={
            <>
              <h1>页面不存在</h1>
              <Link to="/">返回首页</Link>
            </>
          }
        />
      </Route>
    </Routes>
  </BrowserRouter>,
);
