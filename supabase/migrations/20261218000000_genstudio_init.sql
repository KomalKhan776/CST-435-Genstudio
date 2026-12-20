-- GenStudio initial schema
-- Apply with:  supabase db push   (or paste into the Supabase SQL editor)
--
-- Data policy enforced here, not only in application code:
--   * samples never hold raw image bytes. Only a SHA-256 of the full-resolution PNG,
--     the generation parameters, and a base64 thumbnail capped at 4 KB.
--   * the browser (anon key) can only SELECT. Inserts come from the FastAPI service
--     using the service-role key, which bypasses RLS.

create extension if not exists pgcrypto;

-- ---------------------------------------------------------------- runs
create table if not exists public.runs (
    id                         uuid primary key default gen_random_uuid(),
    model_family               text not null check (model_family in ('vae', 'ddpm', 'gan')),
    run_name                   text not null unique,
    dataset                    text not null default 'PneumoniaMNIST-28',
    hyperparameters            jsonb not null default '{}'::jsonb,
    fid                        double precision,
    fid_ci_low                 double precision,
    fid_ci_high                double precision,
    inception_score            double precision,
    inception_score_std        double precision,
    is_ci_low                  double precision,
    is_ci_high                 double precision,
    training_duration          double precision,          -- seconds of wall-clock training
    final_loss                 double precision,
    seed                       bigint,
    weights_sha256             char(64),
    device                     text,
    notes                      text,
    created_at                 timestamptz not null default now()
);

-- ---------------------------------------------------------------- samples
create table if not exists public.samples (
    id                                 uuid primary key default gen_random_uuid(),
    run_id                             uuid not null references public.runs(id) on delete cascade,
    kind                               text not null default 'sample'
                                       check (kind in ('sample', 'interpolation', 'reconstruction')),
    sample_hash                        char(64) not null check (sample_hash ~ '^[0-9a-f]{64}$'),
    generation_seed                    bigint,
    denoising_steps_or_latent_summary  jsonb not null default '{}'::jsonb,
    thumbnail_b64                      text check (thumbnail_b64 is null or octet_length(thumbnail_b64) <= 4096),
    input_sha256                       char(64) check (input_sha256 is null or input_sha256 ~ '^[0-9a-f]{64}$'),
    created_at                         timestamptz not null default now()
);
create index if not exists samples_created_at_idx on public.samples (created_at desc);
create index if not exists samples_run_id_idx     on public.samples (run_id);
create index if not exists samples_hash_idx       on public.samples (sample_hash);

-- ---------------------------------------------------------------- provenance_manifests
create table if not exists public.provenance_manifests (
    id                     uuid primary key default gen_random_uuid(),
    sample_id              uuid not null unique references public.samples(id) on delete cascade,
    signed_manifest_json   jsonb not null,
    signature_alg          text not null default 'Ed25519',
    public_key_fingerprint char(64),
    signed_at              timestamptz not null default now()
);

-- ---------------------------------------------------------------- audit view
create or replace view public.sample_audit
with (security_invoker = true) as
select s.id            as sample_id,
       s.kind,
       s.sample_hash,
       s.generation_seed,
       s.denoising_steps_or_latent_summary,
       s.thumbnail_b64,
       s.input_sha256,
       s.created_at,
       r.id            as run_id,
       r.model_family,
       r.run_name,
       r.fid,
       r.inception_score,
       p.id            as manifest_id,
       p.signature_alg,
       p.public_key_fingerprint,
       p.signed_at
from public.samples s
join public.runs r                     on r.id = s.run_id
left join public.provenance_manifests p on p.sample_id = s.id;

-- ---------------------------------------------------------------- row level security
alter table public.runs                 enable row level security;
alter table public.samples              enable row level security;
alter table public.provenance_manifests enable row level security;

drop policy if exists "anon read runs"      on public.runs;
drop policy if exists "anon read samples"   on public.samples;
drop policy if exists "anon read manifests" on public.provenance_manifests;

create policy "anon read runs"      on public.runs                 for select to anon, authenticated using (true);
create policy "anon read samples"   on public.samples              for select to anon, authenticated using (true);
create policy "anon read manifests" on public.provenance_manifests for select to anon, authenticated using (true);
-- No insert/update/delete policies: only the service role (FastAPI on Render) can write.

-- Some new Supabase projects do not grant these by default; without them PostgREST answers
-- "permission denied" and the API's /healthz reports db: down.
grant usage on schema public to anon, authenticated, service_role;
grant all on all tables in schema public to service_role;
grant select on public.runs, public.samples, public.provenance_manifests, public.sample_audit to anon, authenticated;
