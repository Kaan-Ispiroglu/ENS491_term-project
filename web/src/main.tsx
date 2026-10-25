import { StrictMode, useEffect } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Route, Routes, useLocation } from 'react-router-dom';
import { Shell } from './components/Shell';
import { StoreProvider } from './data/store';
import { Build } from './pages/Build';
import { Conversation } from './pages/Conversation';
import { Dossier } from './pages/Dossier';
import { Home } from './pages/Home';
import { MapView } from './pages/MapView';
import { NewProject } from './pages/NewProject';
import { NotFound } from './pages/NotFound';
import { Scope } from './pages/Scope';
import { Watchlist } from './pages/Watchlist';
import './styles/tokens.css';
import './styles/base.css';

function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <StoreProvider>
      <BrowserRouter future={{ v7_startTransition: true, v7_relativeSplatPath: true }}>
        <ScrollToTop />
        <Routes>
          <Route element={<Shell />}>
            <Route index element={<Home />} />
            <Route path="new" element={<Conversation />} />
            <Route path="new/manual" element={<NewProject />} />
            <Route path="watchlist" element={<Watchlist />} />
            <Route path="p/:id" element={<MapView />} />
            <Route path="p/:id/scope" element={<Scope />} />
            <Route path="p/:id/build" element={<Build />} />
            <Route path="p/:id/gaps/:gapId" element={<Dossier />} />
            <Route path="*" element={<NotFound />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </StoreProvider>
  </StrictMode>,
);
