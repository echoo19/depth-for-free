import { useEffect, useState } from 'react';
import { byId } from './data';
import { parse } from './route';
import { hideTip, TipLayer } from './tip';
import { Board } from './views/Board';
import { ModelView } from './views/ModelView';

export function App() {
  const [route, setRoute] = useState(() => parse(location.hash));
  useEffect(() => {
    const on = () => {
      hideTip();
      setRoute(parse(location.hash));
    };
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  // Inside an iframe, tell the host page how tall the content is so it can size the frame.
  useEffect(() => {
    if (window.parent === window) return;
    const send = () => window.parent.postMessage({ type: 'dff:height', height: document.documentElement.scrollHeight }, '*');
    const ro = new ResizeObserver(send);
    ro.observe(document.body);
    send();
    return () => ro.disconnect();
  }, []);
  return (
    <>
      {route.view === 'model' ? <ModelView m={byId(route.id)!} focus={route.focus} /> : <Board />}
      <TipLayer />
    </>
  );
}
