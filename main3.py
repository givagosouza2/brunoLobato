            "indice_ponto",
            "tempo_inicio",
            "tempo_fim",
            "tempo_pico",
            "duracao",
            "n_frames",
            "pico_distancia",
            "pico_z_aprox",
            "classe_pico",
            "area_excesso_DP_tempo",
            "max_vizinhos_simultaneos"
        ]
    ).to_csv(index=False).encode("utf-8")
else:
    csv_eventos = eventos_df.to_csv(
        index=False
    ).encode("utf-8")

col_down1, col_down2, col_down3 = st.columns(3)

with col_down1:
    st.download_button(
        label="Baixar séries temporais",
        data=csv_series,
        file_name="distancias_delta.csv",
        mime="text/csv"
    )

with col_down2:
    st.download_button(
        label="Baixar resumo por landmark",
        data=csv_resumo,
        file_name="resumo_landmarks.csv",
        mime="text/csv"
    )

with col_down3:
    st.download_button(
        label="Baixar eventos transitórios",
        data=csv_eventos,
        file_name="eventos_transitorios.csv",
        mime="text/csv"
    )


# ============================================================
# NOTAS METODOLÓGICAS
# ============================================================

with st.expander("Como a detecção transitória funciona"):

    st.markdown(
        f"""
### 0. Intervalo de interesse
Antes de qualquer cálculo, o usuário pode restringir a análise por **tempo**
ou **frame**. Apenas o trecho selecionado entra no processamento, permitindo
excluir artefatos de gravação no início e no final do vídeo.

### 1. Alinhamento geométrico
Cada frame do intervalo selecionado é alinhado à face de referência por transformação de
similaridade 2D, removendo translação, rotação e escala global.

### 2. Movimento local
Para cada landmark é calculada a distância euclidiana frame-a-frame:

\[
d_i(t)=\sqrt{{\Delta x_i(t)^2+\Delta y_i(t)^2}}
\]

### 3. Padronização normativa aproximada
O desvio-padrão é reconstruído a partir dos valores de
**Mean** e **Mean + 2 SD** do arquivo normativo:

\[
SD_i \\approx \\frac{{(Mean+2SD)_i-Mean_i}}{{2}}
\]

e:

\[
Z_i(t)=\\frac{{d_i(t)-Mean_i}}{{SD_i}}
\]

### 4. Evento candidato
Um evento começa quando o landmark fica em pelo menos
**{limiar_evento_dp:.0f} DP** durante pelo menos
**{int(min_frames_evento)} frame(s)**.

Gaps de até **{int(max_gap_frames)} frame(s)** podem ser fechados para
não fragmentar um único evento breve.

### 5. Confirmação espacial
{"É exigido que landmarks vizinhos também ultrapassem o limiar durante o episódio." if confirmar_espacialmente else "A confirmação espacial está desativada."}

### 6. Cor da máscara transitória
A cor é definida pelo **maior estrato normativo atingido pelo pico
de um evento confirmado**:

- azul: nenhum evento confirmado;
- verde: pico entre 2 e 3 DP;
- amarelo: pico entre 3 e 4 DP;
- laranja: pico entre 4 e 5 DP;
- vermelho: pico ≥ 5 DP.

Assim, um tique breve não é diluído pela longa duração de períodos
sem movimento.
"""
    )
