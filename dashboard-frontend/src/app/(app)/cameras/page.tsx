"use client";

import { useQuery } from "@tanstack/react-query";

import { CameraTile } from "@/components/cameras/CameraParts";
import { PageBody, PageHeader } from "@/components/shell/Page";
import { Empty, ErrorNote, Skeleton } from "@/components/ui/controls";
import { api } from "@/lib/api";

export default function CamerasPage() {
  const q = useQuery({ queryKey: ["cameras"], queryFn: api.cameras, refetchInterval: 10_000 });
  const d = q.data;
  const live = d?.cameras.filter((c) => c.status === "connected").length ?? 0;
  return (
    <PageBody accent="pink">
      <PageHeader eyebrow="Cameras" title="Every view, at a glance."
        lede={d ? (d.prototype_running ? `${live} of ${d.cameras.filter((c) => c.enabled).length} cameras streaming. Frames refresh every second.`
                                       : "The edge node is not running — start it to see live frames.") : "Live status of every camera."} />
      <ErrorNote error={q.error} />
      {!d ? (
        <div className="grid gap-6 md:grid-cols-2 2xl:grid-cols-3">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-96" />)}</div>
      ) : d.cameras.length === 0 ? (
        <Empty title="No cameras configured">Add cameras in Zaiguard-Prototype/config/cameras.yaml.</Empty>
      ) : (
        <div className="grid gap-6 md:grid-cols-2 2xl:grid-cols-3" data-testid="camera-grid">
          {d.cameras.map((c) => <CameraTile key={c.camera_id} cam={c} />)}
        </div>
      )}
    </PageBody>
  );
}
