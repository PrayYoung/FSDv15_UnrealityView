# Native 1920x1080 JPEG camera ingest vs 256x160 TAESD proxy

Execution **SUCCESS**. Complete **True**. Session release verified **True**. Colab L4 unit ceiling **1.5**.

Only validation scenes (`047`, `074`) were fetched ephemerally in RAM via HTTP Range (zero JPEGs persisted, zero reserved test scenes accessed) along with the compact val cache and sharp step-700 Reality adapter.

## Evidence

![proxy_vs_native_047](proxy_vs_native_047.png)

![proxy_vs_native_074](proxy_vs_native_074.png)

![native_orbit_047](native_orbit_047.gif)

![native_orbit_074](native_orbit_074.gif)

[Frozen protocol](../../NEXT_CAMPAIGNS_PROTOCOL.md)
